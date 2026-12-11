"""Partial reads of a remote ZIP: index, single-request members, CRC check, HTTP Range client."""

import http.server
import io
import re
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest

from pneumonia_cxr.data.remote_zip import (
    LinkExpired,
    RangeNotSupported,
    RefreshingFetch,
    RemoteZip,
    http_fetcher,
    read_url_file,
)

MEMBERS = {
    "CheXpert-v1.0/train/patient00001/study1/view1_frontal.jpg": bytes(range(256)) * 40,
    "CheXpert-v1.0/train/patient00002/study1/view1_frontal.jpg": b"\xff\xd8" + b"x" * 5000,
    "CheXpert-v1.0/README.md": b"hello" * 10,
}


def _zip_bytes() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for i, (name, data) in enumerate(MEMBERS.items()):
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED if i % 2 else zipfile.ZIP_STORED
            with zf.open(info, "w", force_zip64=True) as f:  # zip64 entries, like a 471 GB archive
                f.write(data)
    return buf.getvalue()


class _LocalFetch:
    def __init__(self, blob: bytes):
        self.blob, self.calls = blob, []

    def __call__(self, start: int, end: int) -> bytes:
        self.calls.append((start, end))
        return self.blob[start:end]


def test_reads_members_with_one_request_each():
    blob = _zip_bytes()
    fetch = _LocalFetch(blob)
    rz = RemoteZip(fetch, len(blob))
    assert set(MEMBERS) <= set(rz.infos)
    fetch.calls.clear()
    for name, data in MEMBERS.items():
        assert rz.read(name) == data
    assert len(fetch.calls) == len(MEMBERS)


def test_crc_mismatch_is_detected():
    blob = bytearray(_zip_bytes())
    name = "CheXpert-v1.0/train/patient00001/study1/view1_frontal.jpg"  # stored, so bytes appear verbatim
    rz = RemoteZip(_LocalFetch(bytes(blob)), len(blob))
    pos = rz.infos[name].header_offset + 30 + len(name) + 20
    blob[pos] ^= 0xFF
    corrupted = RemoteZip(_LocalFetch(bytes(blob)), len(blob))
    with pytest.raises(OSError, match="CRC"):
        corrupted.read(name)


def test_read_url_file(tmp_path):
    (tmp_path / "url.txt").write_text("\n  https://example.org/file.zip?sig=abc  \n")
    assert read_url_file(tmp_path / "url.txt") == "https://example.org/file.zip?sig=abc"
    (tmp_path / "bad.txt").write_text("ftp://example.org/x")
    with pytest.raises(ValueError):
        read_url_file(tmp_path / "bad.txt")
    with pytest.raises(FileNotFoundError):
        read_url_file(tmp_path / "missing.txt")


def _serve(blob: bytes, mode: str, valid: set[str] | None = None):
    """``valid``: when given, only these paths are served (signed links); any other is refused."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if mode == "expired" or (valid is not None and self.path not in valid):
                self.send_response(403)
                self.end_headers()
                return
            m = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            if mode == "no-range" or not m:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            start, end = int(m[1]), min(int(m[2]), len(blob) - 1)
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(blob)}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(blob[start : end + 1])

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/data.zip"


def test_http_fetcher_end_to_end():
    blob = _zip_bytes()
    server, url = _serve(blob, "range")
    try:
        size, fetch = http_fetcher(url, timeout=10)
        assert size == len(blob)
        rz = RemoteZip(fetch, size)
        for name, data in MEMBERS.items():
            assert rz.read(name) == data
    finally:
        server.shutdown()


@pytest.mark.parametrize(("mode", "error"), [("no-range", RangeNotSupported), ("expired", LinkExpired)])
def test_http_fetcher_reports_unusable_links(mode, error):
    server, url = _serve(_zip_bytes(), mode)
    try:
        with pytest.raises(error):
            http_fetcher(url, timeout=10)
    finally:
        server.shutdown()


def test_refreshing_fetch_resolves_a_new_link_once_when_it_expires():
    blob, valid, issued = _zip_bytes(), set(), []
    server, url = _serve(blob, "range", valid)
    base = url.rsplit("/", 1)[0]

    def resolve() -> str:  # like the Hub: every call signs a new link; older links stop working
        path = f"/data.zip?signature={len(issued)}"
        issued.append(path)
        valid.clear()
        valid.add(path)
        return base + path

    try:
        fetch = RefreshingFetch(resolve, timeout=10)
        assert fetch.size == len(blob) and len(issued) == 1
        rz = RemoteZip(fetch, fetch.size)
        valid.clear()  # the link expires
        with ThreadPoolExecutor(4) as pool:  # threads sharing one fetch: one refusal, one new link
            assert list(pool.map(rz.read, list(MEMBERS) * 3)) == list(MEMBERS.values()) * 3
        assert len(issued) == 2

        def refused() -> str:  # the Hub no longer signs working links
            issued.append("refused")
            return base + "/refused"

        valid.clear()
        fetch._resolve = refused
        with pytest.raises(LinkExpired):
            rz.read(next(iter(MEMBERS)))
    finally:
        server.shutdown()
