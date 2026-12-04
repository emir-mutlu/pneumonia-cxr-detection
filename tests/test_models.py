import json

import numpy as np
import pytest
import torch

from pneumonia_cxr.gradcam import GradCAM, boxes_to_mask, localisation_scores
from pneumonia_cxr.models import build_model, cam_target_layer


@pytest.mark.parametrize("arch", ["simple_cnn", "resnet18", "convnext_atto", "efficientnet_b0"])
def test_forward_shape_and_gradcam(arch):
    torch.manual_seed(0)
    model = build_model(arch, pretrained=False).eval()
    x = torch.rand(2, 1, 64, 64)
    assert model(x).shape == (2,)
    assert cam_target_layer(model) is not None
    with GradCAM(model) as cam:
        heat, logits = cam(x)
    assert heat.shape == (2, 64, 64)
    assert logits.shape == (2,)
    assert float(heat.min()) >= 0.0 and float(heat.max()) <= 1.0 + 1e-6


def test_rad_dino_patch_map_gradcam_and_layer_decay():
    """RAD-DINO built without its weights: patch tokens become a feature map, so autograd and
    closed-form Grad-CAM agree; with layer decay every transformer block gets its own lr."""
    from pneumonia_cxr.gradcam import ClosedFormGradCAM
    from pneumonia_cxr.train import _param_groups

    torch.manual_seed(0)
    model = build_model("rad_dino", pretrained=False, img_size=56).eval()  # 4 x 4 patches of 14 px
    x = torch.rand(2, 1, 56, 56)
    assert model(x).shape == (2,)
    assert model.backbone.forward_features(model.normalise(x)).shape == (2, 768, 4, 4)
    with GradCAM(model) as gc:
        ref, logit = gc(x)
    with torch.no_grad():
        prob, cam = ClosedFormGradCAM(model)(x)
    assert torch.allclose(prob, torch.sigmoid(logit), atol=1e-5) and torch.allclose(cam, ref, atol=1e-4)
    groups = _param_groups(model, 0.05, 1e-4, layer_decay=0.5)
    lrs = sorted({g["lr"] for g in groups})
    assert len(lrs) == 14 and lrs[-1] == 1e-4 and lrs[0] == pytest.approx(1e-4 * 0.5**13)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    assert len(_param_groups(model, 0.05, 1e-4)) == 2  # without layer decay: decay / no decay


def test_imagenet_normalisation_inside_model():
    model = build_model("resnet18", pretrained=False)
    x = torch.full((1, 1, 8, 8), 0.485)
    assert torch.allclose(model.normalise(x)[:, 0], torch.zeros(1, 8, 8), atol=1e-6)
    assert model.normalise(x).shape[1] == 3


def test_boxes_to_mask_scales_coordinates():
    mask = boxes_to_mask([[512, 0, 512, 512]], orig_w=1024, orig_h=1024, size=8)
    expected = np.zeros((8, 8), bool)
    expected[:4, 4:] = True
    assert np.array_equal(mask, expected)


def test_localisation_scores():
    mask = np.zeros((10, 10), bool)
    mask[:5, :5] = True
    cam = np.zeros((10, 10))
    cam[2, 2] = 1.0
    cam[8, 8] = 1.0
    s = localisation_scores(cam, mask)
    assert s["hit"] == 1.0
    assert s["energy_in_box"] == pytest.approx(0.5)
    assert s["box_fraction"] == pytest.approx(0.25)
    assert json.dumps(s)  # serialisable
