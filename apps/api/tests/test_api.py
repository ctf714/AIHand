"""FastAPI integration tests using a lightweight stubbed analyzer."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.service import AnalysisService
from palm_core.config.settings import Settings
from palm_core.pipeline.analyzer import AnalysisArtifacts, HandNotDetectedError
from palm_core.pipeline.types import (
    AnalysisResponse,
    ClassifiedLineOut,
    HandAlignment,
    HandShapeFeatures,
    InterpretationDimension,
    InterpretationReport,
    LineFeatures,
    QualityReport,
    TopologyResult,
)


class FakeAnalyzer:
    def analyze_image(
        self,
        image_bgr: np.ndarray,
        record_id: str | None = None,
        image_url: str | None = None,
        roi_image_url: str | None = None,
        user_profile=None,
    ) -> AnalysisArtifacts:
        if image_bgr.mean() < 5:
            raise HandNotDetectedError("未检测到手掌")

        roi = np.full((512, 512, 3), 180, dtype=np.uint8)
        eye = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
        lm = np.zeros((21, 2), dtype=np.float32)
        alignment = HandAlignment(
            roi_bgr=roi,
            roi_size=512,
            affine_matrix=eye,
            inv_affine_matrix=eye,
            landmarks_original=lm,
            landmarks_roi=lm,
            handedness="Left",
            was_flipped=False,
            palm_width_roi=200.0,
            palm_height_roi=260.0,
            detection_score=0.98,
        )
        feat = LineFeatures(
            norm_length=0.95,
            straight_length=0.88,
            curvature=1.08,
            max_arch_ratio=0.14,
            mean_angle_deg=-12.0,
            clarity=0.89,
            breaks=0,
            forks=0,
            start_point_norm=(0.82, 0.45),
            end_point_norm=(0.35, 0.34),
            end_zone="under_index",
        )
        line = ClassifiedLineOut(
            line_type="heart_line",
            detected=True,
            confidence=0.94,
            reason="测试感情线",
            segment_ids=[0],
            points_original=[[400.0, 230.0], [180.0, 180.0]],
            points_roi=[[400.0, 230.0], [180.0, 180.0]],
            features=feat,
        )
        resp = AnalysisResponse(
            record_id=record_id or "test_rec_01",
            created_at=datetime.now(timezone.utc).isoformat(),
            image_url=image_url,
            roi_image_url=roi_image_url,
            user_profile=user_profile or {"age": None, "gender": "unspecified"},
            image_meta={"width": 640, "height": 480, "roi_size": 512, "handedness": "Left", "was_flipped": False, "seg_backend": "fake", "candidate_segments": 3},
            quality=QualityReport(width=640, height=480, brightness=180.0, blur_score=150.0, is_acceptable=True),
            landmarks_original=lm.tolist(),
            landmarks_roi=lm.tolist(),
            hand_shape=HandShapeFeatures(palm_aspect_ratio=1.2, finger_to_palm_ratio=0.8, hand_element="水型手", handedness="Left"),
            classifier_backend="deepseek:deepseek-chat",
            lines={
                "heart_line": line,
                "head_line": ClassifiedLineOut(line_type="head_line", detected=False),
                "life_line": ClassifiedLineOut(line_type="life_line", detected=False),
                "fate_line": ClassifiedLineOut(line_type="fate_line", detected=False),
            },
            interpretation=InterpretationReport(
                headline="测试报告",
                overall_summary="测试总结",
                dimensions=[
                    InterpretationDimension(
                        key="emotion",
                        title="情感与人际模式",
                        line_ref="heart_line",
                        summary="感情线修长",
                        detail="测试详情",
                        evidence=["相对长度 0.95"],
                        score=86,
                    )
                ],
            ),
            timing_ms={"total_ms": 120.0},
        )
        topo = TopologyResult(
            skeleton=np.zeros((512, 512), dtype=np.uint8),
            segments=[],
            junction_points=[],
            adjacency={},
            proximity_links=[],
        )
        return AnalysisArtifacts(
            response=resp,
            alignment=alignment,
            prob_map=np.zeros((512, 512), dtype=np.float32),
            topology=topo,
            candidate_overlay_bgr=roi,
            classified_roi_bgr=roi,
            classified_original_bgr=image_bgr,
        )

    def close(self) -> None:
        pass


def _encode_jpg(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_api_analyze_history_and_errors(tmp_path: Path):
    settings = Settings(
        STORAGE_DIR=tmp_path / "uploads",
        DATABASE_PATH=tmp_path / "test.db",
    )
    svc = AnalysisService(settings=settings, analyzer=FakeAnalyzer())  # type: ignore[arg-type]
    app = create_app(service=svc)

    with TestClient(app) as client:
        # Health
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        assert r.json()["version"] == "2.0.0"

        # Valid analyze with optional age & gender
        bright = np.full((480, 640, 3), 180, dtype=np.uint8)
        r = client.post(
            "/api/v1/analyze",
            files={"file": ("palm.jpg", _encode_jpg(bright), "image/jpeg")},
            data={"age": "26", "gender": "male"},
        )
        assert r.status_code == 200
        body = r.json()
        rid = body["record_id"]
        assert body["lines"]["heart_line"]["detected"] is True
        assert body["user_profile"]["age"] == 26
        assert body["user_profile"]["gender"] == "male"

        # Invalid age validation
        r_bad_age = client.post(
            "/api/v1/analyze",
            files={"file": ("palm.jpg", _encode_jpg(bright), "image/jpeg")},
            data={"age": "5"},
        )
        assert r_bad_age.status_code == 400

        # History list & detail
        h = client.get("/api/v1/history")
        assert h.status_code == 200
        assert len(h.json()["items"]) == 1

        d = client.get(f"/api/v1/history/{rid}")
        assert d.status_code == 200
        assert d.json()["record_id"] == rid

        # No-hand 422 error
        black = np.zeros((480, 640, 3), dtype=np.uint8)
        r_err = client.post(
            "/api/v1/analyze",
            files={"file": ("dark.jpg", _encode_jpg(black), "image/jpeg")},
        )
        assert r_err.status_code == 422

        # Delete
        r_del = client.delete(f"/api/v1/history/{rid}")
        assert r_del.status_code == 200
        assert client.get(f"/api/v1/history/{rid}").status_code == 404
