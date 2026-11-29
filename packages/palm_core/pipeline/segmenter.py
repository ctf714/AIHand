"""Stage 2: Palm-line segmentation inference (ONNX Runtime primary, PyTorch fallback)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from palm_core.config.settings import get_settings
from palm_core.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from palm_core.models.seg_net import ResNet34UNet


def _preprocess_roi(roi_bgr: np.ndarray, img_size: int = 512) -> np.ndarray:
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    arr = rgb.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)[None, ...]  # (1, 3, H, W)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


class PalmSegmenter:
    """Runs palm-line probability segmentation on a canonical 512x512 Palm ROI."""

    def __init__(
        self,
        onnx_path: Path | None = None,
        checkpoint_path: Path | None = None,
        img_size: int = 512,
        device: str = "auto",
    ) -> None:
        settings = get_settings()
        self.onnx_path = onnx_path or settings.seg_model_path
        self.checkpoint_path = checkpoint_path or settings.seg_checkpoint_path
        self.img_size = img_size
        self.backend = "none"
        self._ort_session: ort.InferenceSession | None = None
        self._torch_model: ResNet34UNet | None = None
        self._torch_device = torch.device("cpu")

        if self.onnx_path.exists():
            providers = ["CPUExecutionProvider"]
            if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._ort_session = ort.InferenceSession(str(self.onnx_path), providers=providers)
            self.backend = f"onnx:{self._ort_session.get_providers()[0]}"
        elif self.checkpoint_path.exists():
            use_cuda = (device == "cuda") or (device == "auto" and torch.cuda.is_available())
            self._torch_device = torch.device("cuda" if use_cuda else "cpu")
            ckpt = torch.load(self.checkpoint_path, map_location=self._torch_device, weights_only=True)
            model = ResNet34UNet(out_channels=1, pretrained=False).to(self._torch_device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            self._torch_model = model
            self.backend = f"pytorch:{self._torch_device.type}"
        else:
            raise FileNotFoundError(
                f"Neither ONNX model ({self.onnx_path}) nor checkpoint ({self.checkpoint_path}) exists. "
                "Please train the segmentation model first."
            )

    def predict_prob(self, roi_bgr: np.ndarray) -> np.ndarray:
        """Return float32 probability map of shape (H, W) in [0, 1]."""
        h, w = roi_bgr.shape[:2]
        inp = _preprocess_roi(roi_bgr, self.img_size)

        if self._ort_session is not None:
            logits = self._ort_session.run(None, {"image": inp})[0][0, 0]
            prob = _sigmoid(logits).astype(np.float32)
        elif self._torch_model is not None:
            with torch.no_grad():
                t = torch.from_numpy(inp).to(self._torch_device)
                logits = self._torch_model(t)[0, 0].float().cpu().numpy()
                prob = _sigmoid(logits).astype(np.float32)
        else:
            raise RuntimeError("Segmenter not initialized")

        if prob.shape != (h, w):
            prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return prob
