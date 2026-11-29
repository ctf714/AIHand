"""Typed data contracts shared across pipeline stages and FastAPI."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

LineType = Literal["heart_line", "head_line", "life_line", "fate_line", "other"]


class QualityReport(BaseModel):
    width: int
    height: int
    brightness: float
    blur_score: float
    is_acceptable: bool
    warnings: list[str] = Field(default_factory=list)


class LineFeatures(BaseModel):
    norm_length: float = Field(description="Path length normalized by palm width")
    straight_length: float = Field(description="Endpoint distance normalized by palm width")
    curvature: float = Field(description="Arc-to-chord curvature ratio (>=1.0)")
    max_arch_ratio: float = Field(description="Max perpendicular arch height / straight length")
    mean_angle_deg: float = Field(description="Mean orientation in canonical palm frame (deg)")
    clarity: float = Field(description="Mean segmentation probability along the line (0-1)")
    breaks: int = Field(default=0, description="Number of bridged gaps along the line")
    forks: int = Field(default=0, description="Number of branch junctions attached to the line")
    start_point_norm: tuple[float, float] = Field(description="Start (x,y) in [0,1] canonical ROI")
    end_point_norm: tuple[float, float] = Field(description="End (x,y) in [0,1] canonical ROI")
    end_zone: str = Field(default="unknown", description="Anatomical ending zone relative to landmarks")
    head_life_joined_ratio: float | None = Field(
        default=None, description="Overlap/join length between head and life lines if applicable"
    )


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
    overall_summary: str
    dimensions: list[InterpretationDimension] = Field(default_factory=list)
    special_notes: list[str] = Field(default_factory=list)
    generated_by: str = "rule_engine"
    disclaimer: str = (
        "本分析基于计算机视觉提取的掌纹几何特征与传统手相规则生成，仅供趣味与文化参考，不构成任何医疗或决策依据。"
    )


class AnalysisResponse(BaseModel):
    record_id: str
    created_at: str
    image_url: str | None = None
    roi_image_url: str | None = None
    image_meta: dict[str, Any]
    quality: QualityReport
    landmarks_original: list[list[float]]
    landmarks_roi: list[list[float]]
    hand_shape: HandShapeFeatures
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
