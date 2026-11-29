"""End-to-end PalmAnalyzer orchestrating Stages 1 through 5 in a single clean pass."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from palm_core.config.settings import get_settings
from palm_core.interpreter.engine import PalmistryInterpreter
from palm_core.pipeline.aligner import (
    HandAligner,
    assess_image_quality,
    compute_hand_shape,
)
from palm_core.pipeline.classifier import DeepSeekLineClassifier
from palm_core.pipeline.features import extract_line_features
from palm_core.pipeline.segmenter import PalmSegmenter
from palm_core.pipeline.topology import extract_topology
from palm_core.pipeline.types import (
    AnalysisResponse,
    HandAlignment,
    TopologyResult,
    UserProfile,
)

LINE_COLORS_BGR = {
    "heart_line": (80, 90, 255),   # Coral Red
    "head_line": (255, 190, 40),   # Sky Blue
    "life_line": (80, 220, 110),   # Emerald Green
    "fate_line": (220, 110, 255),  # Violet
}


class HandNotDetectedError(ValueError):
    """Raised when MediaPipe cannot locate a hand palm in the submitted image."""


@dataclass
class AnalysisArtifacts:
    response: AnalysisResponse
    alignment: HandAlignment
    prob_map: np.ndarray
    topology: TopologyResult
    candidate_overlay_bgr: np.ndarray
    classified_roi_bgr: np.ndarray
    classified_original_bgr: np.ndarray


def render_classified_lines(
    base_bgr: np.ndarray,
    response: AnalysisResponse,
    in_roi: bool = False,
) -> np.ndarray:
    """Render color-coded major palm lines + subtle landmarks onto an image."""
    vis = base_bgr.copy()
    thickness = 4 if in_roi else max(3, int(min(base_bgr.shape[:2]) / 260))

    # Auxiliary lines faintly in white/gray
    if not in_roi:
        for pts in response.other_lines_original:
            if len(pts) >= 2:
                arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [arr], False, (200, 200, 200), max(1, thickness // 2), cv2.LINE_AA)

    for key, line in response.lines.items():
        if not line.detected:
            continue
        pts = line.points_roi if in_roi else line.points_original
        if len(pts) < 2:
            continue
        arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        color = LINE_COLORS_BGR.get(key, (255, 255, 255))
        cv2.polylines(vis, [arr], False, (20, 20, 20), thickness + 3, cv2.LINE_AA)
        cv2.polylines(vis, [arr], False, color, thickness, cv2.LINE_AA)

    return vis


class PalmAnalyzer:
    """Unified single-inference analyzer suitable for CLI, scripts, and FastAPI."""

    def __init__(
        self,
        enable_deepseek_classifier: bool | None = None,
        enable_deepseek_interpreter: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.aligner = HandAligner(roi_size=settings.roi_size)
        self.segmenter = PalmSegmenter(img_size=settings.roi_size, device=settings.device)
        self.classifier = DeepSeekLineClassifier(enable_deepseek=enable_deepseek_classifier)
        self.interpreter = PalmistryInterpreter(enable_deepseek=enable_deepseek_interpreter)

    def close(self) -> None:
        self.aligner.close()

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        record_id: str | None = None,
        image_url: str | None = None,
        roi_image_url: str | None = None,
        user_profile: UserProfile | None = None,
    ) -> AnalysisArtifacts:
        profile = user_profile or UserProfile()
        t_start = time.perf_counter()
        timing: dict[str, float] = {}

        # Stage 0: Quality check
        quality = assess_image_quality(image_bgr)

        # Stage 1: Hand detection & canonical ROI alignment
        t0 = time.perf_counter()
        alignment = self.aligner.detect_and_align(image_bgr, canonical_flip=True)
        timing["align_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if alignment is None:
            raise HandNotDetectedError(
                "未能在图片中检测到清晰手掌，请将五指自然张开、掌心正对镜头后重新上传。"
            )

        # Stage 2: Lightweight segmentation inference
        t0 = time.perf_counter()
        prob_map = self.segmenter.predict_prob(alignment.roi_bgr)
        timing["segment_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Stage 3A: Skeleton topology graph extraction
        t0 = time.perf_counter()
        topology = extract_topology(prob_map, alignment)
        timing["topology_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Stage 3B: DeepSeek main-line classification (+ heuristic fallback)
        t0 = time.perf_counter()
        lines, other_lines_orig, clf_backend, cand_overlay = self.classifier.classify(
            alignment, topology
        )
        timing["classify_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Stage 4: Landmark-normalized quantitative features, mounts & age timeline
        t0 = time.perf_counter()
        global_features = extract_line_features(
            lines,
            prob_map,
            alignment,
            topology,
            user_profile=profile,
            other_lines_count=len(other_lines_orig),
        )
        hand_shape = compute_hand_shape(alignment)
        timing["features_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # Stage 5: Canon Feature-Vector Retrieval + Eloquent Predictive Interpretation
        t0 = time.perf_counter()
        interpretation = self.interpreter.interpret(
            lines,
            hand_shape,
            global_features=global_features,
            user_profile=profile,
        )
        timing["interpret_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        timing["total_ms"] = round((time.perf_counter() - t_start) * 1000, 1)

        rid = record_id or f"{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        response = AnalysisResponse(
            record_id=rid,
            created_at=datetime.now(timezone.utc).isoformat(),
            image_url=image_url,
            roi_image_url=roi_image_url,
            user_profile=profile,
            image_meta={
                "width": int(image_bgr.shape[1]),
                "height": int(image_bgr.shape[0]),
                "roi_size": alignment.roi_size,
                "handedness": alignment.handedness,
                "was_flipped": alignment.was_flipped,
                "seg_backend": self.segmenter.backend,
                "candidate_segments": len(topology.segments),
                "canon_bank_size": len(self.interpreter.retriever.cards),
            },
            quality=quality,
            landmarks_original=alignment.landmarks_original.round(1).tolist(),
            landmarks_roi=alignment.landmarks_roi.round(1).tolist(),
            hand_shape=hand_shape,
            global_features=global_features,
            classifier_backend=clf_backend,
            lines=lines,
            other_lines_original=other_lines_orig,
            interpretation=interpretation,
            timing_ms=timing,
        )

        classified_roi = render_classified_lines(alignment.roi_bgr, response, in_roi=True)
        classified_orig = render_classified_lines(image_bgr, response, in_roi=False)

        return AnalysisArtifacts(
            response=response,
            alignment=alignment,
            prob_map=prob_map,
            topology=topology,
            candidate_overlay_bgr=cand_overlay,
            classified_roi_bgr=classified_roi,
            classified_original_bgr=classified_orig,
        )

    def analyze_file(
        self,
        image_path: Path,
        user_profile: UserProfile | None = None,
    ) -> AnalysisArtifacts:
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        return self.analyze_image(img, user_profile=user_profile)
