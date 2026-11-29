"""Stage 1: Hand detection, quality assessment, and canonical palm ROI alignment.

Uses MediaPipe HandLandmarker (Tasks API, mediapipe>=0.10) to detect 21 hand landmarks,
rotate the palm upright (wrist -> middle MCP pointing up), optionally mirror horizontally
so the thumb is ALWAYS on the left (canonical frame), and crop a square Palm ROI.
"""

from __future__ import annotations

import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from palm_core.config.settings import get_settings
from palm_core.pipeline.types import HandAlignment, HandShapeFeatures, QualityReport

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20


def ensure_landmarker_model(model_path: Path) -> Path:
    if model_path.exists() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
    return model_path


def assess_image_quality(image_bgr: np.ndarray) -> QualityReport:
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    scale = 640.0 / max(h, w)
    small = (
        cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
        if scale < 1.0
        else gray
    )
    blur_score = float(cv2.Laplacian(small, cv2.CV_64F).var())

    warnings: list[str] = []
    if min(h, w) < 300:
        warnings.append("图片分辨率偏低，建议上传 640px 以上清晰手掌照。")
    if brightness < 45:
        warnings.append("画面偏暗，可能影响掌纹提取，建议在光线充足处拍摄。")
    elif brightness > 240:
        warnings.append("画面过曝，掌纹对比度偏低，建议避免强光直射。")
    if blur_score < 25:
        warnings.append("图片略显模糊，建议对焦手掌纹路重新拍摄。")

    return QualityReport(
        width=w,
        height=h,
        brightness=round(brightness, 2),
        blur_score=round(blur_score, 2),
        is_acceptable=min(h, w) >= 160 and brightness >= 20,
        warnings=warnings,
    )


def apply_affine_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Transform (N, 2) points by a 2x3 affine matrix."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return pts.reshape(0, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    hom = np.hstack([pts, ones])
    return (hom @ matrix.T).astype(np.float32)


def compute_hand_shape(alignment: HandAlignment) -> HandShapeFeatures:
    lm = alignment.landmarks_roi
    palm_w = float(np.linalg.norm(lm[INDEX_MCP] - lm[PINKY_MCP]))
    palm_h = float(np.linalg.norm(lm[WRIST] - lm[MIDDLE_MCP]))
    middle_finger = float(np.linalg.norm(lm[MIDDLE_MCP] - lm[MIDDLE_TIP]))

    aspect = palm_h / max(palm_w, 1e-6)
    finger_ratio = middle_finger / max(palm_h, 1e-6)

    # Calibrated against N=1036 MediaPipe-aligned PLSU palms (medians: aspect=1.564, finger_ratio=0.907)
    is_long_palm = aspect >= 1.56
    is_long_finger = finger_ratio >= 0.91
    if not is_long_palm and not is_long_finger:
        element = "土型手（方掌短指・务实稳健）"
    elif is_long_palm and not is_long_finger:
        element = "火型手（长掌短指・行动力强）"
    elif not is_long_palm and is_long_finger:
        element = "风型手（方掌长指・理性善思）"
    else:
        element = "水型手（长掌长指・细腻敏锐）"

    return HandShapeFeatures(
        palm_aspect_ratio=round(aspect, 3),
        finger_to_palm_ratio=round(finger_ratio, 3),
        hand_element=element,
        handedness=alignment.handedness,
    )


class HandAligner:
    """Detects a palm using MediaPipe and warps it into a canonical 512x512 ROI."""

    def __init__(
        self,
        model_path: Path | None = None,
        roi_size: int = 512,
        roi_scale: float = 1.65,
        min_detection_confidence: float = 0.35,
    ) -> None:
        settings = get_settings()
        resolved = ensure_landmarker_model(model_path or settings.hand_landmarker_path)
        self.roi_size = roi_size
        self.roi_scale = roi_scale

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_detection_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def close(self) -> None:
        if hasattr(self, "_landmarker") and self._landmarker is not None:
            self._landmarker.close()

    def _detect_raw(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float] | None:
        h, w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        result = self._landmarker.detect(mp_image)
        if not result.hand_landmarks:
            return None

        lm_list = result.hand_landmarks[0]
        pts = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
        score = 1.0
        if result.handedness and result.handedness[0]:
            score = float(result.handedness[0][0].score)
        return pts, score

    def detect_and_align(
        self,
        image_bgr: np.ndarray,
        canonical_flip: bool = True,
    ) -> HandAlignment | None:
        detected = self._detect_raw(image_bgr)
        if detected is None:
            h, w = image_bgr.shape[:2]
            pad = int(max(h, w) * 0.15)
            padded = cv2.copyMakeBorder(
                image_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE
            )
            detected_pad = self._detect_raw(padded)
            if detected_pad is None:
                return None
            pts_pad, score = detected_pad
            pts = pts_pad - np.array([pad, pad], dtype=np.float32)
        else:
            pts, score = detected

        wrist = pts[WRIST]
        mid_mcp = pts[MIDDLE_MCP]
        vec = mid_mcp - wrist
        angle_rad = math.atan2(vec[1], vec[0])
        rot_rad = -math.pi / 2.0 - angle_rad
        rot_deg = math.degrees(rot_rad)

        palm_anchor_pts = pts[[WRIST, THUMB_CMC, THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]]
        center = palm_anchor_pts.mean(axis=0)

        palm_w = float(np.linalg.norm(pts[INDEX_MCP] - pts[PINKY_MCP]))
        palm_h = float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP]))
        palm_scale = max(palm_w, palm_h, 32.0)

        box_size = palm_scale * self.roi_scale
        scale = self.roi_size / box_size

        m_rot = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), -rot_deg, scale)
        m_rot[0, 2] += self.roi_size * 0.5 - center[0]
        m_rot[1, 2] += self.roi_size * 0.5 - center[1]

        pts_upright = apply_affine_points(pts, m_rot)
        palm_center_upright = pts_upright[[WRIST, THUMB_CMC, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]].mean(axis=0)
        shift_x = self.roi_size * 0.5 - float(palm_center_upright[0])
        shift_y = self.roi_size * 0.52 - float(palm_center_upright[1])
        m_rot[0, 2] += shift_x
        m_rot[1, 2] += shift_y
        pts_upright = apply_affine_points(pts, m_rot)

        thumb_on_left = bool(pts_upright[THUMB_MCP, 0] < pts_upright[PINKY_MCP, 0])
        handedness = "Left" if thumb_on_left else "Right"

        was_flipped = False
        m_final = m_rot.copy()
        if canonical_flip and not thumb_on_left:
            flip_mat = np.array(
                [[-1.0, 0.0, float(self.roi_size - 1)], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            m_3x3 = np.vstack([m_rot, [0.0, 0.0, 1.0]])
            m_final = (flip_mat @ m_3x3)[:2, :]
            was_flipped = True

        inv_m = cv2.invertAffineTransform(m_final)
        roi_bgr = cv2.warpAffine(
            image_bgr,
            m_final,
            (self.roi_size, self.roi_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        landmarks_roi = apply_affine_points(pts, m_final)
        palm_w_roi = float(np.linalg.norm(landmarks_roi[INDEX_MCP] - landmarks_roi[PINKY_MCP]))
        palm_h_roi = float(np.linalg.norm(landmarks_roi[WRIST] - landmarks_roi[MIDDLE_MCP]))

        return HandAlignment(
            roi_bgr=roi_bgr,
            roi_size=self.roi_size,
            affine_matrix=m_final.astype(np.float32),
            inv_affine_matrix=inv_m.astype(np.float32),
            landmarks_original=pts,
            landmarks_roi=landmarks_roi,
            handedness=handedness,
            was_flipped=was_flipped,
            palm_width_roi=palm_w_roi,
            palm_height_roi=palm_h_roi,
            detection_score=score,
        )

    def warp_mask(self, mask: np.ndarray, alignment: HandAlignment) -> np.ndarray:
        return cv2.warpAffine(
            mask,
            alignment.affine_matrix,
            (alignment.roi_size, alignment.roi_size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
