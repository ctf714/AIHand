"""Typed data contracts shared across pipeline stages, canon retriever, and FastAPI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

LineType = Literal["heart_line", "head_line", "life_line", "fate_line", "other"]
GenderType = Literal["male", "female", "unspecified"]


class UserProfile(BaseModel):
    age: int | None = Field(default=None, ge=10, le=99, description="Optional user age for timeline anchoring")
    gender: GenderType = Field(default="unspecified", description="Optional gender for classical hand-side context")


class QualityReport(BaseModel):
    width: int
    height: int
    brightness: float
    blur_score: float
    is_acceptable: bool
    warnings: list[str] = Field(default_factory=list)


class TimelineEvent(BaseModel):
    line_type: LineType
    event_type: str = Field(description="fork | break | inflection | head_life_split | fate_cross | clarity_shift")
    arc_t: float = Field(ge=0.0, le=1.0, description="Fractional position along the line")
    age_mid: int = Field(description="Estimated age on classical timing scale")
    age_range: str = Field(description="Human-readable age window, e.g. 26-30岁")
    mount_zone: str = Field(default="明堂")
    note: str = ""


class LineFeatures(BaseModel):
    norm_length: float = Field(description="Path length normalized by palm width")
    straight_length: float = Field(description="Endpoint distance normalized by palm width")
    curvature: float = Field(description="Arc-to-chord curvature ratio (>=1.0)")
    max_arch_ratio: float = Field(description="Max perpendicular arch height / straight length")
    mean_angle_deg: float = Field(description="Mean orientation in canonical palm frame (deg)")
    clarity: float = Field(description="Mean segmentation probability along the line (0-1)")
    early_clarity: float = Field(default=0.0, description="Clarity on first 1/3 of line")
    mid_clarity: float = Field(default=0.0, description="Clarity on middle 1/3 of line")
    late_clarity: float = Field(default=0.0, description="Clarity on final 1/3 of line")
    clarity_trend: str = Field(default="steady", description="rising | steady | fading")
    breaks: int = Field(default=0, description="Number of bridged gaps along the line")
    forks: int = Field(default=0, description="Number of branch junctions attached to the line")
    start_point_norm: tuple[float, float] = Field(description="Start (x,y) in [0,1] canonical ROI")
    end_point_norm: tuple[float, float] = Field(description="End (x,y) in [0,1] canonical ROI")
    start_mount: str = Field(default="明堂", description="Anatomical mount / Nine-Palace start zone")
    end_mount: str = Field(default="明堂", description="Anatomical mount / Nine-Palace end zone")
    end_zone: str = Field(default="unknown", description="Anatomical ending zone code")
    head_life_joined_ratio: float | None = Field(
        default=None, description="Overlap/join length between head and life lines"
    )
    head_life_split_age: int | None = Field(
        default=None, description="Estimated independence age from head-life join ratio"
    )


class PalmGlobalFeatures(BaseModel):
    tian_ren_gap_ratio: float | None = Field(
        default=None, description="Vertical Heart-Head gap at mid-palm normalized by palm height"
    )
    mingtang_state: str = Field(default="balanced", description="narrow | balanced | wide")
    is_simian_line: bool = Field(default=False, description="Heart and Head fused into single transverse crease")
    is_chuan_palm: bool = Field(default=False, description="Heart, Head, Life all clearly separated (川字掌)")
    head_life_relation: str = Field(
        default="moderate_join",
        description="simian | wide_separated | separated | slight_join | moderate_join | long_join",
    )
    total_detected_main: int = 0
    auxiliary_line_count: int = 0
    hand_role_note: str = Field(
        default="", description="Classical先天/后天 hand reading note combining gender and handedness"
    )
    timeline_events: list[TimelineEvent] = Field(default_factory=list)


class ClassifiedLineOut(BaseModel):
    line_type: LineType
    detected: bool
    confidence: float = 0.0
    reason: str = ""
    segment_ids: list[int] = Field(default_factory=list)
    points_original: list[list[float]] = Field(
        default_factory=list, description="Ordered polyline [[x,y], ...] in original image coords"
    )
    points_roi: list[list[float]] = Field(
        default_factory=list, description="Ordered polyline [[x,y], ...] in canonical ROI coords"
    )
    features: LineFeatures | None = None


class HandShapeFeatures(BaseModel):
    palm_aspect_ratio: float = Field(description="Palm length / palm width")
    finger_to_palm_ratio: float = Field(description="Middle finger length / palm length")
    hand_element: str = Field(description="Classical hand shape classification")
    handedness: str = Field(description="Detected palm side: Left / Right / Unknown")


class MatchedCanonCard(BaseModel):
    canon_id: str
    category: str
    title: str
    source: str
    classical_quote: str
    similarity: float = Field(ge=0.0, le=1.0)
    matched_reason: str = ""


class TimelinePrediction(BaseModel):
    stage_label: str = Field(description="e.g. 近三年关键窗口 / 而立之交")
    age_range: str = Field(description="e.g. 26–29岁")
    relation_to_now: str = Field(
        default="future", description="past_echo | current_window | near_term | mid_long_term"
    )
    theme: str = Field(description="Short poetic yet clear theme title")
    prediction: str = Field(description="Concrete, non-generic trend forecast")
    advice: str = Field(description="Actionable guidance for this window")
    anchor_basis: str = Field(description="Which palm line geometric anchor supports this timing")


class BlindSpotItem(BaseModel):
    title: str
    issue: str
    advice: str


class InterpretationDimension(BaseModel):
    key: str
    title: str
    line_ref: str | None = None
    summary: str
    detail: str
    evidence: list[str] = Field(default_factory=list)
    score: int = Field(default=75, ge=0, le=100)


class InterpretationReport(BaseModel):
    headline: str
    archetype_tag: str = ""
    overall_summary: str
    strengths: list[str] = Field(default_factory=list)
    blind_spots: list[BlindSpotItem] = Field(default_factory=list)
    timeline_predictions: list[TimelinePrediction] = Field(default_factory=list)
    dimensions: list[InterpretationDimension] = Field(default_factory=list)
    special_notes: list[str] = Field(default_factory=list)
    matched_canons: list[MatchedCanonCard] = Field(default_factory=list)
    generated_by: str = "canon_vector_engine"
    disclaimer: str = (
        "本报告结合计算机视觉提取的掌纹几何特征、传统相学典籍向量映射与流年推演模型生成，仅供文化赏析与自我观照参考，不构成医疗、法律或投资依据。"
    )


class AnalysisResponse(BaseModel):
    record_id: str
    created_at: str
    image_url: str | None = None
    roi_image_url: str | None = None
    user_profile: UserProfile = Field(default_factory=UserProfile)
    image_meta: dict[str, Any]
    quality: QualityReport
    landmarks_original: list[list[float]]
    landmarks_roi: list[list[float]]
    hand_shape: HandShapeFeatures
    global_features: PalmGlobalFeatures = Field(default_factory=PalmGlobalFeatures)
    classifier_backend: str
    lines: dict[str, ClassifiedLineOut]
    other_lines_original: list[list[list[float]]] = Field(default_factory=list)
    interpretation: InterpretationReport
    timing_ms: dict[str, float] = Field(default_factory=dict)


@dataclass
class HandAlignment:
    roi_bgr: np.ndarray
    roi_size: int
    affine_matrix: np.ndarray  # 2x3 original -> canonical ROI
    inv_affine_matrix: np.ndarray  # 2x3 canonical ROI -> original
    landmarks_original: np.ndarray  # (21, 2) float32 in original pixel coords
    landmarks_roi: np.ndarray  # (21, 2) float32 in ROI pixel coords
    handedness: str  # "Left" | "Right"
    was_flipped: bool
    palm_width_roi: float
    palm_height_roi: float
    detection_score: float


@dataclass
class CandidateSegment:
    seg_id: int
    points: np.ndarray  # (N, 2) float32 ordered (x, y) in canonical ROI coords
    length_px: float
    mean_prob: float
    start_node: int
    end_node: int
    mean_angle_deg: float
    curvature: float
    start_dir: tuple[float, float]
    end_dir: tuple[float, float]
    nearest_landmarks: dict[str, float] = field(default_factory=dict)


@dataclass
class TopologyResult:
    skeleton: np.ndarray  # uint8 (H, W) 0/255
    segments: list[CandidateSegment]
    junction_points: list[tuple[float, float]]
    adjacency: dict[int, list[int]]
    proximity_links: list[dict[str, Any]]
