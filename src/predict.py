"""Demo: classify any chest X-ray with the final model (D15: EfficientNet-B0) and save a Grad-CAM overlay.

The image goes through exactly the training/test pipeline (grayscale -> squash 224 INTER_AREA ->
ImageNet normalization), the fine-tuned EfficientNet-B0 gives P(pneumonia), and the decision uses the
D13 threshold chosen on validation (read from outputs/06_evaluation/thresholds.csv).
Educational project: NOT a medical device.

Usage (project root, venv active):
  python src/predict.py IMAGE [IMAGE ...] [--out outputs/predict]
Output: one PNG per image (original + Grad-CAM) and predictions.csv in --out.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from dataset import normalize  # noqa: E402
from models import build_model  # noqa: E402
from preprocessing import preprocess  # noqa: E402

RUN, ARCH = "efficientnet_b0_ft", "efficientnet_b0"  # chosen on validation only (D12/D15)


class GradCAM:
    """Same implementation as src/07_gradcam.py: CAM = ReLU(sum_k mean(dlogit/dA_k) * A_k)."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model, self.acts, self.grads = model, None, None
        layer.register_forward_hook(self._keep_activation)

    def _keep_activation(self, module, inputs, output):
        self.acts = output
        output.register_hook(self._keep_gradient)

    def _keep_gradient(self, grad):
        self.grads = grad

    def __call__(self, x: torch.Tensor):
        self.model.zero_grad()
        logit = self.model(x)
        logit.sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).detach().cpu().numpy(), float(logit.item())


def main() -> None:
    ap = argparse.ArgumentParser(description="Pneumonia demo with the final model (EfficientNet-B0 fine-tuned)")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/predict"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    thr = pd.read_csv("outputs/06_evaluation/thresholds.csv").query("model == @RUN and rule == 'val_sens95'")
    threshold = float(thr["threshold"].iloc[0])
    model = build_model(ARCH, pretrained=False)
    model.load_state_dict(torch.load(Path("checkpoints") / f"{RUN}.pt", map_location="cpu"))
    model.eval()  # BatchNorm uses stored statistics, Dropout off
    cam_fn = GradCAM(model, model.backbone.features)  # last convolutional stage, as in src/07_gradcam.py

    rows = []
    for path in args.images:
        img = preprocess(path)                                  # 224x224 uint8, same as training
        x = normalize(torch.from_numpy(img)[None]).unsqueeze(0)  # 1x3x224x224
        cam, logit = cam_fn(x)
        p = 1.0 / (1.0 + np.exp(-logit))
        label = "PNEUMONIA" if p >= threshold else "NORMAL"
        rows.append({"image": str(path), "p_pneumonia": round(p, 4), "threshold": round(threshold, 4), "prediction": label})

        fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
        axes[0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[0].set_title("Girdi (224x224)", fontsize=10)
        axes[1].imshow(img, cmap="gray", vmin=0, vmax=255)
        axes[1].imshow(cam, cmap="jet", alpha=0.4)
        axes[1].set_title(f"Grad-CAM: pnömoni lehine kanıt\nP(pnömoni) = {p:.3f} -> {label}", fontsize=10)
        for a in axes:
            a.axis("off")
        fig.suptitle(f"{path.name}  (eşik {threshold:.3f}, doğrulamada seçildi)", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(args.out / f"{path.stem}_predict.png", dpi=110)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "predictions.csv", index=False)
    print(df.to_string(index=False))
    print(f"\nSaved to {args.out}/  (educational project, not a medical device)")


if __name__ == "__main__":
    main()
