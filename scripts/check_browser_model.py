"""Browser feasibility check of a trained run for the static demo (gates B1-B4 of
docs/preregistration_public_rad_dino.md). Validation images only; no test image is used.

    python scripts/check_browser_model.py runs/<name> --site <folder> [--pngs 50]

1. Builds the static demo for the run in <folder>, like ``deploy_space.py --local`` (which always
   uses models/): the browser ONNX with the closed-form Grad-CAM output, and the run's
   model_meta.json (from ``pneumo export``, which also checks parity on random inputs and times
   ONNX Runtime on the CPU).
2. B1: size of the fp16-stored browser ONNX.
3. B4: closed-form against autograd Grad-CAM on real validation images (the export asserts it on
   random inputs).
4. B3: the browser ONNX on the serving pipeline (``preprocess_for_model``, as the browser resizes)
   against the PyTorch scores of ``pneumo evaluate``'s pipeline, on every validation image of the
   run's public training hospitals: AUROC of each and the share of identical decisions at the
   global threshold.
5. Writes ``--pngs`` public RSNA validation images (256 px cache, as PNG) to <folder>/valimgs with
   the Python probabilities, for timing in the browser (gate B2 is measured there).

Results: <folder>/browser_check.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import deploy_space  # noqa: E402 - scripts/ is on sys.path when this file runs as a script

SEED = 20261211


def cached_images(source: str, rows: np.ndarray) -> np.ndarray:
    """uint8 (N, 256, 256) images of the given cache rows."""
    from pneumonia_cxr.paths import images_path

    arr = np.load(images_path(source), mmap_mode="r")
    return np.stack([np.asarray(arr[int(i)]).reshape(arr.shape[-2:]) for i in rows])


def onnx_probabilities(sess, images: np.ndarray, img_size: int, batch: int = 8) -> np.ndarray:
    from pneumonia_cxr.data.imaging import preprocess_for_model

    out = []
    for start in range(0, len(images), batch):
        x = np.concatenate([preprocess_for_model(im, img_size) for im in images[start : start + batch]])
        out.append(sess.run(["probability"], {"image": x})[0])
    return np.concatenate(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--pngs", type=int, default=50)
    parser.add_argument("--cam-images", type=int, default=8, help="validation images per source for B4")
    args = parser.parse_args()

    import onnxruntime as ort
    import torch
    from PIL import Image
    from sklearn.metrics import roc_auc_score

    from pneumonia_cxr.data.dataset import make_dataset
    from pneumonia_cxr.export import export_browser_onnx, export_onnx
    from pneumonia_cxr.gradcam import ClosedFormGradCAM, GradCAM
    from pneumonia_cxr.metrics import sigmoid
    from pneumonia_cxr.paths import PUBLIC_SOURCES
    from pneumonia_cxr.train import _loader, get_device, load_checkpoint, predict_logits

    run_dir, site = args.run_dir.resolve(), args.site.resolve()
    report: dict = {"run": run_dir.name}

    # 1-2. Static site, meta and browser ONNX (B1).
    deploy_space.build_static(site, "model_browser.onnx")
    export_dir = site.parent / f"{site.name}_export"
    export_onnx(run_dir, export_dir)
    meta = json.loads((export_dir / "model_meta.json").read_text(encoding="utf-8"))
    (site / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    t = time.perf_counter()
    onnx_path = export_browser_onnx(run_dir, site / "model_browser.onnx")
    report["export_seconds"] = round(time.perf_counter() - t, 1)
    report["onnx_mb"] = round(onnx_path.stat().st_size / 1e6, 1)
    report["onnx_cpu_latency_ms_batch1"] = meta.get("onnx_cpu_latency_ms_batch1")
    report["onnx_parity_random_inputs"] = meta.get("onnx_parity_max_abs_diff")
    print(f"B1: {report['onnx_mb']} MB", flush=True)

    device = get_device()
    model, ckpt = load_checkpoint(run_dir, device)
    size, temperature, threshold = ckpt["config"]["img_size"], ckpt["temperature"], ckpt["threshold"]
    sources = [s for s in ckpt["config"]["sources"] if s in PUBLIC_SOURCES]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(SEED)

    # 3. B4 on real validation images.
    cam_diffs, prob_diffs = [], []
    closed = ClosedFormGradCAM(model, temperature).eval()
    for source in sources:
        ds = make_dataset(source, "val", False, size)
        for i in rng.choice(len(ds), args.cam_images, replace=False):
            x = ds[int(i)][0].unsqueeze(0).to(device)
            with torch.no_grad():
                prob, cam = closed(x)
            with GradCAM(model) as gc:
                ref_cam, logit = gc(x)
            cam_diffs.append(float((cam - ref_cam).abs().max()))
            prob_diffs.append(float((prob - torch.sigmoid(logit / temperature)).abs().max()))
    report["closed_form_cam_max_abs_diff"] = max(cam_diffs)
    report["closed_form_prob_max_abs_diff"] = max(prob_diffs)
    print(f"B4: closed-form vs autograd Grad-CAM {max(cam_diffs):.1e} on {len(cam_diffs)} images", flush=True)

    # 4. B3 on every validation image of the public training hospitals.
    report["agreement"] = {}
    for source in sources:
        ds = make_dataset(source, "val", False, size)
        y = ds.labels.astype(int)
        p_torch = sigmoid(predict_logits(model, _loader(ds, 32, False, 2), device) / temperature)
        t = time.perf_counter()
        p_onnx = onnx_probabilities(sess, cached_images(source, ds.indices), size)
        seconds = time.perf_counter() - t
        diff = np.abs(p_torch - p_onnx)
        a_torch, a_onnx = float(roc_auc_score(y, p_torch)), float(roc_auc_score(y, p_onnx))
        report["agreement"][source] = {
            "n": len(y),
            "auroc_torch": a_torch,
            "auroc_onnx": a_onnx,
            "auroc_abs_diff": abs(a_torch - a_onnx),
            "decision_agreement": float(np.mean((p_torch >= threshold) == (p_onnx >= threshold))),
            "abs_diff_median": float(np.median(diff)),
            "abs_diff_p99": float(np.percentile(diff, 99)),
            "abs_diff_max": float(diff.max()),
            "onnx_cpu_seconds_per_image": seconds / len(y),
        }
        print(f"B3 {source}: {report['agreement'][source]}", flush=True)

    # 5. Public RSNA validation PNGs for the browser timing, with the Python probabilities.
    ds = make_dataset("rsna", "val", False, size)
    pick = np.sort(rng.choice(len(ds), args.pngs, replace=False))
    images = cached_images("rsna", ds.indices[pick])
    p_onnx = onnx_probabilities(sess, images, size)
    loader = _loader(torch.utils.data.Subset(ds, pick.tolist()), 32, False, 0)
    p_torch = sigmoid(predict_logits(model, loader, device) / temperature)
    out = site / "valimgs"
    out.mkdir(exist_ok=True)
    files = []
    for k, (im, po, pt) in enumerate(zip(images, p_onnx, p_torch, strict=True)):
        name = f"val_{k:03d}.png"
        Image.fromarray(im).save(out / name)
        files.append({"file": name, "p_onnx": float(po), "p_torch": float(pt)})
    (out / "manifest.json").write_text(json.dumps({"files": files}, indent=2), encoding="utf-8")

    (site / "browser_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
