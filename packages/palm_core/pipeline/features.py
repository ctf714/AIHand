"""Stage 4: Landmark-normalized geometric feature extraction for classified palm lines."""

from __future__ import annotations

import math

import numpy as np

from palm_core.pipeline.aligner import (
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    THUMB_MCP,
    WRIST,
)
from palm_core.pipeline.classifier import stitch_segments_ordered
from palm_core.pipeline.types import (
    ClassifiedLineOut,
    HandAlignment,
    LineFeatures,
    TopologyResult,
)


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts.astype(np.float32), axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _max_arch_ratio(pts: np.ndarray) -> float:
    """Max perpendicular deviation from the start->end chord divided by chord length."""
    if len(pts) < 3:
        return 0.0
    p0 = pts[0]
    p1 = pts[-1]
    chord = p1 - p0
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-3:
        return 0.0
    # 2D cross product magnitude / chord_len gives perpendicular distance
    rel = pts - p0[None, :]
    cross = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0])
    max_h = float((cross / chord_len).max())
    return max_h / chord_len


def _classify_end_zone(
    line_key: str,
    pts_roi: np.ndarray,
    alignment: HandAlignment,
) -> str:
    if len(pts_roi) < 2:
        return "unknown"
    lm = alignment.landmarks_roi
    end = pts_roi[-1]
    start = pts_roi[0]

    idx_x = float(lm[INDEX_MCP, 0])
    mid_x = float(lm[MIDDLE_MCP, 0])
    ring_x = float(lm[RING_MCP, 0])
    wrist_y = float(lm[WRIST, 1])
    mcp_y = float(np.mean(lm[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], 1]))
    palm_h = max(wrist_y - mcp_y, 1.0)

    if line_key == "heart_line":
        # Heart line runs right -> left (pinky -> index)
        if end[0] <= idx_x + 0.25 * (mid_x - idx_x):
            return "under_index"
        if end[0] <= mid_x - 0.15 * (mid_x - idx_x):
            return "between_index_middle"
        if end[0] <= mid_x + 0.45 * (ring_x - mid_x):
            return "under_middle"
        return "under_ring_or_short"

    if line_key == "head_line":
        # Head line runs left -> right; measure slope drop relative to horizontal
        # Empirically calibrated for canonical aligned palms (natural baseline diagonal is ~24-38 deg)
        dy = float(end[1] - start[1])
        dx = max(float(end[0] - start[0]), 1.0)
        slope_deg = math.degrees(math.atan2(dy, dx))
        if slope_deg < 24.0:
            return "horizontal_rational"
        if slope_deg < 38.0:
            return "gentle_balanced_slope"
        return "deep_moon_mount_slope"

    if line_key == "life_line":
        # Measure how far down toward wrist and how wide horizontally the arc sweeps
        reach_y = (float(end[1]) - mcp_y) / palm_h
        max_x_norm = (float(pts_roi[:, 0].max()) - float(lm[THUMB_MCP, 0])) / max(
            alignment.palm_width_roi, 1.0
        )
        if reach_y >= 0.72 and max_x_norm >= 0.48:
            return "deep_wide_arc"
        if reach_y >= 0.72:
            return "deep_narrow_arc"
        return "moderate_reach"

    if line_key == "fate_line":
        rel_y = (float(end[1]) - mcp_y) / palm_h
        if rel_y <= 0.22:
            return "reaches_middle_finger"
        if rel_y <= 0.45:
            return "stops_near_heart"
        return "lower_palm_segment"

    return "unknown"


def _count_attached_forks(seg_ids: list[int], topology: TopologyResult) -> int:
    """Count junction nodes touching this line that branch into non-line segments."""
    if not seg_ids:
        return 0
    assigned = set(seg_ids)
    seg_by_id = {s.seg_id: s for s in topology.segments}
    fork_nodes: set[int] = set()

    for sid in seg_ids:
        seg = seg_by_id.get(sid)
        if seg is None:
            continue
        for nb_id in topology.adjacency.get(sid, []):
            if nb_id not in assigned:
                # Identify shared node id
                nb = seg_by_id.get(nb_id)
                if nb is None:
                    continue
                for n in (seg.start_node, seg.end_node):
                    if n >= 0 and n in (nb.start_node, nb.end_node):
                        fork_nodes.add(n)
    return len(fork_nodes)


def extract_line_features(
    lines: dict[str, ClassifiedLineOut],
    prob_map: np.ndarray,
    alignment: HandAlignment,
    topology: TopologyResult,
) -> dict[str, ClassifiedLineOut]:
    """Populate `features` on each detected ClassifiedLineOut in-place and return dict."""
    seg_by_id = {s.seg_id: s for s in topology.segments}
    h, w = prob_map.shape[:2]
    s = float(alignment.roi_size)
    palm_w = max(alignment.palm_width_roi, 1.0)

    # First compute head/life joint relationship
    head_ids = set(lines["head_line"].segment_ids) if "head_line" in lines else set()
    life_ids = set(lines["life_line"].segment_ids) if "life_line" in lines else set()
    shared_hl = head_ids & life_ids

    stitched_cache: dict[str, tuple[np.ndarray, int]] = {}
    for key, line in lines.items():
        if line.detected and line.segment_ids:
            stitched_cache[key] = stitch_segments_ordered(line.segment_ids, seg_by_id, key)

    joined_ratio: float | None = None
    if "head_line" in stitched_cache and "life_line" in stitched_cache:
        if shared_hl:
            shared_len = sum(seg_by_id[sid].length_px for sid in shared_hl if sid in seg_by_id)
            joined_ratio = round(shared_len / palm_w, 3)
        else:
            p_head = stitched_cache["head_line"][0]
            p_life = stitched_cache["life_line"][0]
            if len(p_head) > 0 and len(p_life) > 0:
                start_dist = float(np.linalg.norm(p_head[0] - p_life[0])) / palm_w
                joined_ratio = 0.0 if start_dist > 0.12 else round(0.05, 3)

    for key, line in lines.items():
        if not line.detected or key not in stitched_cache:
            continue
        pts_roi, breaks = stitched_cache[key]
        if len(pts_roi) < 2:
            continue

        path_len = _polyline_length(pts_roi)
        straight_len = float(np.linalg.norm(pts_roi[-1] - pts_roi[0]))
        norm_length = path_len / palm_w
        norm_straight = straight_len / palm_w
        curvature = path_len / max(straight_len, 1e-3)
        arch_ratio = _max_arch_ratio(pts_roi)

        dx = float(pts_roi[-1, 0] - pts_roi[0, 0])
        dy = float(pts_roi[-1, 1] - pts_roi[0, 1])
        mean_angle = math.degrees(math.atan2(dy, dx))

        ix = np.clip(np.round(pts_roi[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(pts_roi[:, 1]).astype(int), 0, h - 1)
        clarity = float(prob_map[iy, ix].mean())

        forks = _count_attached_forks(line.segment_ids, topology)
        end_zone = _classify_end_zone(key, pts_roi, alignment)

        line.features = LineFeatures(
            norm_length=round(norm_length, 3),
            straight_length=round(norm_straight, 3),
            curvature=round(curvature, 3),
            max_arch_ratio=round(arch_ratio, 3),
            mean_angle_deg=round(mean_angle, 1),
            clarity=round(clarity, 3),
            breaks=breaks,
            forks=forks,
            start_point_norm=(round(float(pts_roi[0, 0]) / s, 3), round(float(pts_roi[0, 1]) / s, 3)),
            end_point_norm=(round(float(pts_roi[-1, 0]) / s, 3), round(float(pts_roi[-1, 1]) / s, 3)),
            end_zone=end_zone,
            head_life_joined_ratio=joined_ratio if key in ("head_line", "life_line") else None,
        )

    return lines
