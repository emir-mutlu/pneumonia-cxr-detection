"""Read selected members of a very large remote ZIP without downloading the whole archive.

CheXpert is distributed as one 471 GB ZIP, FORA as 392 ZIPs of about 4.7 GB. Only a small part
of them is needed, so this module reads an archive's central directory and then fetches each
wanted member with one HTTP Range request, checking its CRC-32. Nothing but the requested bytes
is transferred and nothing is written to disk here.

The download link is a personal, time-limited signed URL. Callers keep it in a local,
git-ignored file or resolve it afresh (:class:`RefreshingFetch`); this module never prints or
logs it.
"""

from __future__ import annotations

import http.client
import re
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path

Fetch = Callable[[int, int], bytes]  # (start, end_exclusive) -> exactly end - start bytes

_LOCAL_HEADER = struct.Struct("<4s2B4HL2L2H")  # same layout as zipfile.structFileHeader


class RangeNotSupported(RuntimeError):
    """The server ignored the Range header, so partial downloads are impossible."""


class LinkExpired(RuntimeError):
    """The signed download link was refused (expired or not authorised)."""


def read_url_file(path: Path) -> str:
    """Read a signed URL from a local file (first non-empty line)."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Put the dataset's download link in that file (one line); it stays on this computer."
        )
    url = next((line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()), "")
    if not url.lower().startswith("https://"):
        raise ValueError(f"{path} must contain one https:// download link.")
    return url


def http_fetcher(url: str, timeout: int = 120, retries: int = 6) -> tuple[int, Fetch]:
    """Return (archive size, fetch) for a URL that supports HTTP Range requests."""

    def request(start: int, end: int) -> tuple[bytes, str]:
        req = urllib.request.Request(
            url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "pneumonia-cxr"}
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 206:
                    raise RangeNotSupported(f"Server answered {r.status} instead of 206 Partial Content.")
                return r.read(), r.headers.get("Content-Range", "")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise LinkExpired(f"Download link refused ({e.code}); it has probably expired. Get a new one.") from None
            raise

    def fetch(start: int, end: int) -> bytes:
        for attempt in range(retries):
            try:
                data, _ = request(start, end)
                if len(data) != end - start:
                    raise OSError(f"short read: {len(data)} of {end - start} bytes")
                return data
            except (RangeNotSupported, LinkExpired):
                raise
            except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError):
                if attempt == retries - 1:
                    raise
                time.sleep(min(60, 2**attempt))
        raise AssertionError("unreachable")

    _, content_range = request(0, 1)
    match = re.search(r"/(\d+)$", content_range)
    if not match:
        raise RangeNotSupported("Server did not report the archive size (no Content-Range).")
    return int(match[1]), fetch


class RefreshingFetch:
    """A :data:`Fetch` over a signed URL that expires. ``resolve()`` returns a fresh URL; when the
    server refuses the current one (:class:`LinkExpired`), it is resolved again and the request
    repeated, up to ``max_refresh`` times in a row. Safe to share between threads: one refusal
    triggers one new URL. ``size`` is the file size."""

    def __init__(self, resolve: Callable[[], str], timeout: int = 120, retries: int = 6, max_refresh: int = 3):
        self._resolve, self._timeout, self._retries, self._max_refresh = resolve, timeout, retries, max_refresh
        self._lock = threading.Lock()
        self._generation = 0
        self.size, self._fetch = http_fetcher(resolve(), timeout, retries)

    def __call__(self, start: int, end: int) -> bytes:
        for _ in range(self._max_refresh):
            generation, fetch = self._generation, self._fetch
            try:
                return fetch(start, end)
            except LinkExpired:
                with self._lock:
                    if generation == self._generation:  # no other thread has refreshed it meanwhile
                        self.size, self._fetch = http_fetcher(self._resolve(), self._timeout, self._retries)
                        self._generation += 1
        return self._fetch(start, end)  # a refusal of the newest URL propagates


class _RangeFile:
    """Minimal seekable read-only file over ``fetch`` (enough for zipfile to read the index)."""

    def __init__(self, fetch: Fetch, size: int, block: int = 1 << 20):
        self._fetch, self.size, self._block = fetch, size, block
        self._pos, self._cache_start, self._cache = 0, -1, b""

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self.size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        n = max(0, min(n, self.size - self._pos))
        if n == 0:
            return b""
        start, end = self._pos, self._pos + n
        cached = self._cache_start <= start and end <= self._cache_start + len(self._cache)
        if cached:
            out = self._cache[start - self._cache_start : end - self._cache_start]
        elif n >= self._block:
            out = self._fetch(start, end)
        else:
            self._cache_start = start
            self._cache = self._fetch(start, min(self.size, start + self._block))
            out = self._cache[:n]
        self._pos = end
        return out


class RemoteZip:
    """Index of a remote ZIP; ``read(name)`` fetches one member with a single range request."""

    def __init__(self, fetch: Fetch, size: int):
        self._fetch, self.size = fetch, size
        with zipfile.ZipFile(_RangeFile(fetch, size)) as zf:  # reads only the central directory
            self.infos = {i.filename: i for i in zf.infolist() if not i.is_dir()}

    def __contains__(self, name: str) -> bool:
        return name in self.infos

    def read(self, name: str) -> bytes:
        info = self.infos[name]
        if info.flag_bits & 0x1:
            raise NotImplementedError(f"{name} is encrypted")
        start = info.header_offset
        guess = _LOCAL_HEADER.size + len(info.filename.encode()) + 256 + info.compress_size
        blob = self._fetch(start, min(self.size, start + guess))
        fields = _LOCAL_HEADER.unpack(blob[: _LOCAL_HEADER.size])
        if fields[0] != b"PK\x03\x04":
            raise OSError(f"Bad local header for {name}")
        data_start = _LOCAL_HEADER.size + fields[-2] + fields[-1]
        need = data_start + info.compress_size
        if len(blob) < need:
            blob += self._fetch(start + len(blob), start + need)
        raw = blob[data_start:need]
        if info.compress_type == zipfile.ZIP_STORED:
            data = raw
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(raw, -15)
        else:
            raise NotImplementedError(f"{name}: compression method {info.compress_type}")
        if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
            raise OSError(f"CRC mismatch for {name}")
        return data
