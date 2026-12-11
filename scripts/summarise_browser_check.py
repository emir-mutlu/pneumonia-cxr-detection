"""Browser gates (rule B) of a pre-registered demo candidate, from the browser checks and timings.

    python scripts/summarise_browser_check.py configs/compare/<plan>.yaml --candidate <site> \
        --released <site> --timings <timings.json> --out reports/browser_check_<plan>.json

<site>: a folder written by scripts/check_browser_model.py (its browser_check.json gives B1, B3 and
B4). <timings.json>: the output of scripts/time_browser_demo.mjs with the labels candidate/<mode>
and released/<mode>; gate B2 uses the single_thread pair, measured in one browser session. The
limits are the plan's ``browser_gates``. Writes aggregates only.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import yaml


def timing_summary(run: dict) -> dict:
    wall, ms = [r["wall"] for r in run["res"]], [r["ms"] for r in run["res"]]
    return {
        "images": len(wall),
        "warm_up_images": len(run["warm"]),
        "cross_origin_isolated": run["coi"],
        "wasm_threads": run["threads"],
        "model_load_seconds": run["loadSeconds"],
        "median_analysis_ms": statistics.median(wall),
        "median_inference_ms": statistics.median(ms),
        "min_analysis_ms": min(wall),
        "max_analysis_ms": max(wall),
        "max_abs_prob_diff_vs_python_onnx": max(abs(r["p"] - r["p_onnx"]) for r in run["res"]),
        "max_abs_prob_diff_vs_pytorch": max(abs(r["p"] - r["p_torch"]) for r in run["res"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--released", type=Path, required=True)
    parser.add_argument("--timings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    limit = plan["browser_gates"]
    cand = json.loads((args.candidate / "browser_check.json").read_text(encoding="utf-8"))
    rel = json.loads((args.released / "browser_check.json").read_text(encoding="utf-8"))
    raw = json.loads(args.timings.read_text(encoding="utf-8"))
    timings: dict[str, dict] = {}
    for run in raw["runs"]:
        model, mode = run["label"].split("/")
        timings.setdefault(mode, {})[model] = timing_summary(run)

    st = timings["single_thread"]
    ratio = st["candidate"]["median_analysis_ms"] / st["released"]["median_analysis_ms"]
    b3 = {
        source: {
            "auroc_abs_diff": a["auroc_abs_diff"],
            "decision_agreement": a["decision_agreement"],
            "passed": a["auroc_abs_diff"] <= limit["max_val_auroc_diff"]
            and a["decision_agreement"] >= limit["min_val_decision_agreement"],
        }
        for source, a in cand["agreement"].items()
    }
    gates = {
        "B1_size": {
            "onnx_mb": cand["onnx_mb"],
            "limit_mb": limit["max_onnx_mb"],
            "passed": cand["onnx_mb"] <= limit["max_onnx_mb"],
        },
        "B2_speed": {
            "candidate_median_ms": st["candidate"]["median_analysis_ms"],
            "released_median_ms": st["released"]["median_analysis_ms"],
            "ratio": ratio,
            "limit_ratio": limit["max_latency_ratio"],
            "passed": ratio <= limit["max_latency_ratio"],
        },
        "B3_agreement": {"sources": b3, "passed": all(x["passed"] for x in b3.values())},
        "B4_heat_map": {
            "closed_form_cam_max_abs_diff": cand["closed_form_cam_max_abs_diff"],
            "limit": limit["max_closed_form_cam_diff"],
            "passed": cand["closed_form_cam_max_abs_diff"] <= limit["max_closed_form_cam_diff"],
        },
    }
    out = {
        "plan": plan["name"],
        "candidate": cand["run"],
        "released": rel["run"],
        "images": "public validation images only (Kermany, RSNA)",
        "browser": raw["browser"],
        "user_agent": raw["userAgent"],
        "gates": gates,
        "rule_b_passed": all(g["passed"] for g in gates.values()),
        "browser_timings": timings,
        "python_checks": {"candidate": cand, "released": rel},
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gates": gates, "rule_b_passed": out["rule_b_passed"]}, indent=2))


if __name__ == "__main__":
    main()
