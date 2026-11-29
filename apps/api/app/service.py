"""Service layer managing lazy PalmAnalyzer lifecycle, file storage, and SQLite records."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.db import HistoryStore
from palm_core.config.settings import Settings, get_settings
from palm_core.pipeline.analyzer import PalmAnalyzer
from palm_core.pipeline.types import AnalysisResponse, UserProfile


class AnalysisService:
    def __init__(self, settings: Settings | None = None, analyzer: PalmAnalyzer | None = None) -> None:
        self.settings = settings or get_settings()
        self.storage_dir: Path = self.settings.storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.store = HistoryStore(self.settings.database_path)
        self._analyzer = analyzer
        self._lock = threading.Lock()

    def _get_analyzer(self) -> PalmAnalyzer:
        if self._analyzer is None:
            with self._lock:
                if self._analyzer is None:
                    self._analyzer = PalmAnalyzer()
        return self._analyzer

    def health(self) -> dict[str, Any]:
        seg_ready = (
            self.settings.seg_model_path.exists()
            or self.settings.seg_checkpoint_path.exists()
        )
        lm_ready = self.settings.hand_landmarker_path.exists()
        return {
            "status": "ok" if (seg_ready and lm_ready) else "degraded",
            "version": "2.0.0",
            "models": {
                "hand_landmarker": lm_ready,
                "segmentation": seg_ready,
                "seg_onnx": self.settings.seg_model_path.exists(),
            },
            "deepseek": {
                "configured": bool(self.settings.deepseek_api_key),
                "model": self.settings.deepseek_model,
                "classifier_enabled": self.settings.enable_deepseek_classifier,
                "interpreter_enabled": self.settings.enable_deepseek_interpreter,
            },
        }

    def analyze_bytes(
        self,
        raw_bytes: bytes,
        filename: str = "upload.jpg",
        user_profile: UserProfile | None = None,
    ) -> AnalysisResponse:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError("无法解码上传的图片，请上传有效的 JPG / PNG / WebP 图像。")

        # Cap extreme ultra-high-res photos to 1920px max edge for fast responsive UX
        h, w = image_bgr.shape[:2]
        max_edge = max(h, w)
        if max_edge > 1920:
            scale = 1920.0 / max_edge
            image_bgr = cv2.resize(
                image_bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )

        record_id = f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        orig_name = f"{record_id}_orig.jpg"
        roi_name = f"{record_id}_roi.jpg"
        image_url = f"/static/uploads/{orig_name}"
        roi_url = f"/static/uploads/{roi_name}"

        analyzer = self._get_analyzer()
        # MediaPipe Tasks & ONNX/PyTorch serialized cleanly under lock for thread safety
        with self._lock:
            artifacts = analyzer.analyze_image(
                image_bgr,
                record_id=record_id,
                image_url=image_url,
                roi_image_url=roi_url,
                user_profile=user_profile,
            )

        cv2.imwrite(str(self.storage_dir / orig_name), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(
            str(self.storage_dir / roi_name),
            artifacts.alignment.roi_bgr,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

        self.store.save(artifacts.response, filename=filename, image_relpath=orig_name, roi_relpath=roi_name)
        return artifacts.response

    def list_history(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.list_recent(limit=limit)

    def get_record(self, record_id: str) -> AnalysisResponse | None:
        return self.store.get(record_id)

    def delete_record(self, record_id: str) -> bool:
        deleted, files = self.store.delete(record_id)
        if deleted:
            for rel in files:
                p = self.storage_dir / rel
                if p.exists():
                    p.unlink(missing_ok=True)
        return deleted

    def close(self) -> None:
        if self._analyzer is not None:
            self._analyzer.close()
