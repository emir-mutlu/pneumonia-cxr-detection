"""Clinical web demo: static UI, model info, examples and the Grad-CAM analysis endpoint."""

import base64
import importlib
import io

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def client(model_dir, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    import app.web as web

    web = importlib.reload(web)
    with TestClient(web.app) as c:
        yield c


def test_ui_and_static_assets(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "app.js" in page.text and "Research use only" in page.text
    assert 'id="calib"' in page.text and "static/site-calibration.js" in page.text  # local calibration panel
    for name in ("app.js", "styles.css", "site-calibration.js"):
        assert client.get(f"/static/{name}").status_code == 200


def test_static_site_ships_every_asset_the_page_loads(tmp_path):
    """The free Space is built by scripts/deploy_space.py: each static/ file index.html loads must be copied."""
    import importlib.util
    import re
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "deploy_space", Path(__file__).resolve().parents[1] / "scripts" / "deploy_space.py"
    )
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    site = deploy.build_static(tmp_path / "site", "model_browser.onnx")
    html = (site / "index.html").read_text(encoding="utf-8")
    assets = set(re.findall(r'(?:src|href)="(static/[^"]+)"', html))
    assert {"static/engine-browser.js", "static/site-calibration.js", "static/app.js"} <= assets
    assert all((site / a).is_file() for a in assets), assets


def test_model_info_and_examples(client):
    info = client.get("/api/model").json()
    assert info["img_size"] == 64 and 0 < info["threshold"] < 1
    assert info["name"] == "tiny"  # site profiles record the model they were fitted on
    examples = client.get("/api/examples").json()
    assert {e["reference"] for e in examples} == {"pneumonia", "normal"}
    assert client.get(f"/examples/{examples[0]['file']}").status_code == 200


def test_analyse_returns_probability_heatmap_and_region(client, png_bytes):
    r = client.post("/api/analyse", files={"file": ("x.png", png_bytes, "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["positive"] == (body["probability"] >= body["threshold"])
    assert body["region"]["side"] in {"left", "right"}
    assert body["region"]["zone"] in {"upper", "middle", "lower"}
    image = Image.open(io.BytesIO(base64.b64decode(body["image"]["png"])))
    heat = Image.open(io.BytesIO(base64.b64decode(body["heatmap"]["png"])))
    assert image.size == heat.size == (260, 300)
    assert heat.mode == "RGBA"


def test_analyse_rejects_bad_input(client):
    assert client.post("/api/analyse", files={"file": ("x.png", b"", "image/png")}).status_code == 400
    assert client.post("/api/analyse", files={"file": ("x.png", b"garbage", "image/png")}).status_code == 400


def test_strongest_region_uses_radiological_convention():
    from app.web import strongest_region

    heat = np.zeros((90, 90))
    heat[80, 10] = 1.0  # image left, bottom -> patient's right lower zone
    region = strongest_region(heat)
    assert (region["side"], region["zone"]) == ("right", "lower")


def test_every_ui_string_exists_in_english_and_turkish():
    """Each text the page shows comes from app.js's I18N table, in both languages."""
    import re
    from pathlib import Path

    static = Path(__file__).resolve().parents[1] / "app" / "static"
    js = (static / "app.js").read_text(encoding="utf-8")
    table = js[js.index("const I18N = {") : js.index("\n};", js.index("const I18N = {"))]
    key = re.compile(r"^    (\w+):", re.M)
    en = set(key.findall(table[table.index("\n  en: {") : table.index("\n  tr: {")]))
    tr = set(key.findall(table[table.index("\n  tr: {") :]))
    assert len(en) > 200
    # Turkish keeps nouns singular after a number, so it needs no "_one" variants.
    assert {k for k in en - tr if not k.endswith("_one")} == set()
    assert tr <= en
    html = (static / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'data-i18n(?:-aria|-ph)?="(\w+)"', html))
    used |= set(re.findall(r'\bt\("(\w+)"\)', js)) | set(re.findall(r'\btn\("(\w+)",', js))  # literal keys
    assert used - en == set()
