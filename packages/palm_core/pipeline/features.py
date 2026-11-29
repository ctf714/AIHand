"""Stage 4: Fine-grained landmark-normalized feature extraction, Seven Mounts / Nine Palaces
mapping, and classical 35/50-age timeline event extraction.
"""

from __future__ import annotations

import math

import numpy as np

from palm_core.pipeline.aligner import (
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    THUMB_CMC,
    THUMB_MCP,
    WRIST,
)
from palm_core.pipeline.classifier import stitch_segments_ordered
from palm_core.pipeline.types import (
    ClassifiedLineOut,
    HandAlignment,
    LineFeatures,
    PalmGlobalFeatures,
    TimelineEvent,
    TopologyResult,
    UserProfile,
)


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts.astype(np.float32), axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _cumulative_arc_t(pts: np.ndarray) -> np.ndarray:
    """Return fractional arc-length parameter t in [0, 1] for each point."""
    if len(pts) <= 1:
        return np.zeros((len(pts),), dtype=np.float32)
    diffs = np.diff(pts.astype(np.float32), axis=0)
    seg_lens = np.sqrt((diffs ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    return (cum / max(total, 1e-6)).astype(np.float32)


def _max_arch_ratio(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    p0, p1 = pts[0], pts[-1]
    chord = p1 - p0
    chord_len = float(np.linalg.norm(chord))
    if chord_len < 1e-3:
        return 0.0
    rel = pts - p0[None, :]
    cross = np.abs(rel[:, 0] * chord[1] - rel[:, 1] * chord[0])
    return float((cross / chord_len).max()) / chord_len


def classify_mount_zone(pt: np.ndarray, alignment: HandAlignment) -> str:
    """Map an (x, y) point in canonical ROI to classical Nine-Palace / Seven-Mount name."""
    lm = alignment.landmarks_roi
    x, y = float(pt[0]), float(pt[1])

    idx_x, idx_y = float(lm[INDEX_MCP, 0]), float(lm[INDEX_MCP, 1])
    mid_x, mid_y = float(lm[MIDDLE_MCP, 0]), float(lm[MIDDLE_MCP, 1])
    ring_x, ring_y = float(lm[RING_MCP, 0]), float(lm[RING_MCP, 1])
    pinky_x, pinky_y = float(lm[PINKY_MCP, 0]), float(lm[PINKY_MCP, 1])
    wrist_x, wrist_y = float(lm[WRIST, 0]), float(lm[WRIST, 1])
    thumb_x, thumb_y = float(lm[THUMB_MCP, 0]), float(lm[THUMB_MCP, 1])
    tcmc_x, tcmc_y = float(lm[THUMB_CMC, 0]), float(lm[THUMB_CMC, 1])

    mcp_y = float(np.mean([idx_y, mid_y, ring_y, pinky_y]))
    palm_h = max(wrist_y - mcp_y, 1.0)
    rel_y = (y - mcp_y) / palm_h

    # Upper finger-root belt: Jupiter / Saturn / Apollo / Mercury
    if rel_y < 0.36:
        if x <= idx_x + 0.25 * (mid_x - idx_x):
            return "木星丘（巽宫・食指下）"
        if x <= mid_x - 0.15 * (mid_x - idx_x):
            return "木土交界（巽离之间）"
        if x <= mid_x + 0.45 * (ring_x - mid_x):
            return "土星丘（离宫・中指下）"
        if x <= ring_x + 0.45 * (pinky_x - ring_x):
            return "太阳丘（坤宫・无名指下）"
        return "水星丘（兑宫・小指下）"

    # Lower palm near wrist
    if rel_y > 0.72:
        if x < wrist_x - 0.15 * alignment.palm_width_roi:
            return "金星丘下缘（艮宫）"
        if x > wrist_x + 0.18 * alignment.palm_width_roi:
            return "太阴月丘（乾宫・远行直觉区）"
        return "坎宫腕区（掌根中下）"

    # Mid-palm zones: Thumb web / First Mars / Venus / Plain of Mars / Second Mars / Upper Moon
    if x < idx_x and y >= thumb_y - 0.25 * palm_h:
        if y < (thumb_y + tcmc_y) * 0.55:
            return "震宫虎口区（第一火星丘）"
        return "金星丘（艮宫・大鱼际）"

    if x > ring_x:
        if rel_y >= 0.54:
            return "太阴月丘（乾宫・想象直觉区）"
        return "第二火星丘（兑乾交界）"

    return "明堂中宫（火星平原）"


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
        if end[0] <= idx_x + 0.25 * (mid_x - idx_x):
            return "under_index"
        if end[0] <= mid_x - 0.15 * (mid_x - idx_x):
            return "between_index_middle"
        if end[0] <= mid_x + 0.45 * (ring_x - mid_x):
            return "under_middle"
        return "under_ring_or_short"

    if line_key == "head_line":
        dy = float(end[1] - start[1])
        dx = max(float(end[0] - start[0]), 1.0)
        slope_deg = math.degrees(math.atan2(dy, dx))
        if slope_deg < 24.0:
            return "horizontal_rational"
        if slope_deg < 38.0:
            return "gentle_balanced_slope"
        return "deep_moon_mount_slope"

    if line_key == "life_line":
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
        if rel_y <= 0.24:
            return "reaches_middle_finger"
        if rel_y <= 0.48:
            return "stops_near_heart"
        return "lower_palm_segment"

    return "unknown"


def _estimate_age_on_line(
    line_key: str,
    pt: np.ndarray,
    arc_t: float,
    alignment: HandAlignment,
    head_y_mid: float | None = None,
    heart_y_mid: float | None = None,
) -> int:
    """Map a point on a palm line to classical age timing (anchored at 35 and 50)."""
    lm = alignment.landmarks_roi
    idx_x = float(lm[INDEX_MCP, 0])
    mid_x = float(lm[MIDDLE_MCP, 0])
    ring_x = float(lm[RING_MCP, 0])
    pinky_x = float(lm[PINKY_MCP, 0])
    wrist_y = float(lm[WRIST, 1])
    mcp_y = float(np.mean(lm[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], 1]))

    if line_key == "head_line":
        # Classical Benham/Chinese rule: index vertical ≈ 18, middle vertical = 35, ring ≈ 50, pinky ≈ 65
        x = float(pt[0])
        if x <= mid_x:
            frac = (x - idx_x) / max(mid_x - idx_x, 1.0)
            age = 18.0 + frac * 17.0
        elif x <= ring_x:
            frac = (x - mid_x) / max(ring_x - mid_x, 1.0)
            age = 35.0 + frac * 15.0
        else:
            frac = (x - ring_x) / max(pinky_x - ring_x, 1.0)
            age = 50.0 + frac * 15.0
        return int(np.clip(round(age), 14, 72))

    if line_key == "life_line":
        # Classical Life Line scale: thumb-index web start ≈ 15, thumb-to-pinky diagonal intersection = 35, wrist ≈ 72
        # Compute vertical y of the thumb_mcp -> pinky_mcp diagonal at pt.x
        p_t, p_p = lm[THUMB_MCP], lm[PINKY_MCP]
        dx = max(float(p_p[0] - p_t[0]), 1.0)
        diag_y = float(p_t[1] + (pt[0] - p_t[0]) / dx * (p_p[1] - p_t[1]))
        # Anchor life line top near mcp_y + 0.15 * palm_h (~15 yrs), diagonal (~35 yrs), wrist (~72 yrs)
        palm_h = max(wrist_y - mcp_y, 1.0)
        y_start = mcp_y + 0.15 * palm_h
        y_35 = max(y_start + 25.0, min(wrist_y - 40.0, diag_y))
        y = float(pt[1])
        if y <= y_35:
            frac = (y - y_start) / max(y_35 - y_start, 1.0)
            age = 15.0 + frac * 20.0
        else:
            frac = (y - y_35) / max(wrist_y - y_35, 1.0)
            age = 35.0 + frac * 37.0
        # Blend slightly with arc_t for smooth monotonicity
        age_arc = 15.0 + arc_t * 55.0
        return int(np.clip(round(0.65 * age + 0.35 * age_arc), 14, 76))

    if line_key == "fate_line":
        # Bottom-up: wrist ≈ 20, Head Line cross = 35, Heart Line cross = 50, Saturn MCP ≈ 65
        y = float(pt[1])
        y_35 = head_y_mid if head_y_mid is not None else (mcp_y + 0.48 * (wrist_y - mcp_y))
        y_50 = heart_y_mid if heart_y_mid is not None else (mcp_y + 0.28 * (wrist_y - mcp_y))
        if y >= y_35:
            frac = (wrist_y - y) / max(wrist_y - y_35, 1.0)
            age = 20.0 + frac * 15.0
        elif y >= y_50:
            frac = (y_35 - y) / max(y_35 - y_50, 1.0)
            age = 35.0 + frac * 15.0
        else:
            frac = (y_50 - y) / max(y_50 - mcp_y, 1.0)
            age = 50.0 + frac * 16.0
        return int(np.clip(round(age), 18, 70))

    # Heart line (pinky -> index): approximate emotional phases 20 -> 55
    return int(np.clip(round(20.0 + arc_t * 36.0), 18, 60))


def _format_age_window(age_mid: int, half_span: int = 2) -> str:
    lo = max(14, age_mid - half_span)
    hi = min(75, age_mid + half_span)
    return f"{lo}–{hi}岁"


def _find_attached_fork_points(
    seg_ids: list[int],
    pts_roi: np.ndarray,
    topology: TopologyResult,
    exclude_seg_ids: set[int] | None = None,
    exclude_nodes: set[int] | None = None,
) -> list[tuple[np.ndarray, float]]:
    """Return list of (point_xy, arc_t) where genuine auxiliary branches attach to this line.

    Segments belonging to other classified main lines (e.g. the Head-Life origin Y-split
    or Fate-Head/Heart crossings) are excluded via `exclude_seg_ids`, and shared origin
    junctions (e.g. Head-Life Y-node when a stem is unclassified) via `exclude_nodes`.
    """
    if not seg_ids or len(pts_roi) < 2:
        return []
    assigned = set(seg_ids)
    ignored = assigned | (exclude_seg_ids or set())
    ignored_nodes = exclude_nodes or set()
    seg_by_id = {s.seg_id: s for s in topology.segments}
    cum_t = _cumulative_arc_t(pts_roi)
    seen_nodes: set[int] = set()
    hits: list[tuple[np.ndarray, float]] = []

    for sid in seg_ids:
        seg = seg_by_id.get(sid)
        if seg is None:
            continue
        for nb_id in topology.adjacency.get(sid, []):
            if nb_id in ignored:
                continue
            nb = seg_by_id.get(nb_id)
            if nb is None:
                continue
            for n, ep in ((seg.start_node, seg.points[0]), (seg.end_node, seg.points[-1])):
                if n >= 0 and n not in seen_nodes and n not in ignored_nodes and n in (nb.start_node, nb.end_node):
                    seen_nodes.add(n)
                    dists = np.linalg.norm(pts_roi - ep[None, :], axis=1)
                    idx = int(np.argmin(dists))
                    hits.append((pts_roi[idx].copy(), float(cum_t[idx])))
    return hits


def _find_major_inflection(pts_roi: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    """Find the strongest interior direction-change bend along a curve (if angle > 28 deg)."""
    if len(pts_roi) < 12:
        return None
    cum_t = _cumulative_arc_t(pts_roi)
    step = max(3, len(pts_roi) // 10)
    best_deg = 0.0
    best_idx = -1

    for i in range(step, len(pts_roi) - step):
        if cum_t[i] < 0.18 or cum_t[i] > 0.85:
            continue
        v1 = pts_roi[i] - pts_roi[i - step]
        v2 = pts_roi[i + step] - pts_roi[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 5.0 or n2 < 5.0:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        deg = math.degrees(math.acos(cos_a))
        if deg > best_deg:
            best_deg = deg
            best_idx = i

    if best_idx >= 0 and best_deg >= 26.0:
        return pts_roi[best_idx].copy(), float(cum_t[best_idx]), best_deg
    return None


def _compute_hand_role_note(handedness: str, user_profile: UserProfile) -> str:
    """Classical先天/后天 hand note respecting both gender and left/right traditions."""
    if handedness == "Left":
        if user_profile.gender == "female":
            return "此为左手：传统相法中左手多主先天根基与早年本命（35岁前底色），亦对应女性后天情感与内在修为之参照；如能合参右手，可更全面印证后天变化。"
        if user_profile.gender == "male":
            return "此为左手：传统男左女右与先天手之说均以左手重看本命根基、祖荫与早中年运势大局；建议日后可再拍右手对照35岁后后天走势。"
        return "此为左手：正统相法多以左手观先天根基与35岁前本命底色，可与右手后天修为互参印证。"
    if handedness == "Right":
        if user_profile.gender == "female":
            return "此为右手：传统相法中右手偏重后天造化、35岁后现实运势与当下境遇（亦合女性右手主参之习），最能映照近几年的真实状态与走向。"
        if user_profile.gender == "male":
            return "此为右手：正统相法以右手观后天造化、个人努力与35岁后实际走势，最贴近当下现实格局与近几年流年动向。"
        return "此为右手：正统相法多以右手观后天造化、35岁后实际运势与当下现实格局。"
    return "单手已提取主纹特征，左右合参可进一步区分先天底色与后天演进。"


def extract_line_features(
    lines: dict[str, ClassifiedLineOut],
    prob_map: np.ndarray,
    alignment: HandAlignment,
    topology: TopologyResult,
    user_profile: UserProfile | None = None,
    other_lines_count: int = 0,
) -> PalmGlobalFeatures:
    """Populate rich `LineFeatures` on each line and return `PalmGlobalFeatures` with timeline events."""
    profile = user_profile or UserProfile()
    seg_by_id = {s.seg_id: s for s in topology.segments}
    h, w = prob_map.shape[:2]
    s = float(alignment.roi_size)
    palm_w = max(alignment.palm_width_roi, 1.0)
    palm_h = max(alignment.palm_height_roi, 1.0)

    head_ids = set(lines["head_line"].segment_ids) if "head_line" in lines else set()
    life_ids = set(lines["life_line"].segment_ids) if "life_line" in lines else set()
    heart_ids = set(lines["heart_line"].segment_ids) if "heart_line" in lines else set()
    fate_ids = set(lines["fate_line"].segment_ids) if "fate_line" in lines else set()
    all_main_ids = head_ids | life_ids | heart_ids | fate_ids
    shared_hl = head_ids & life_ids
    head_nodes = {
        n
        for sid in head_ids
        if sid in seg_by_id
        for n in (seg_by_id[sid].start_node, seg_by_id[sid].end_node)
        if n >= 0
    }
    life_nodes = {
        n
        for sid in life_ids
        if sid in seg_by_id
        for n in (seg_by_id[sid].start_node, seg_by_id[sid].end_node)
        if n >= 0
    }
    hl_origin_nodes = head_nodes & life_nodes

    stitched_cache: dict[str, tuple[np.ndarray, int]] = {}
    for key, line in lines.items():
        if line.detected and line.segment_ids:
            stitched_cache[key] = stitch_segments_ordered(line.segment_ids, seg_by_id, key)

    # Head-Life origin relation (Benham's full spectrum)
    joined_ratio: float | None = None
    split_age: int | None = None
    head_life_relation = "moderate_join"
    is_chuan_palm = False

    if "head_line" in stitched_cache and "life_line" in stitched_cache:
        p_head = stitched_cache["head_line"][0]
        p_life = stitched_cache["life_line"][0]
        if shared_hl:
            shared_len = sum(seg_by_id[sid].length_px for sid in shared_hl if sid in seg_by_id)
            joined_ratio = round(shared_len / palm_w, 3)
            if joined_ratio >= 0.25:
                head_life_relation = "long_join"
                split_age = int(np.clip(round(24 + (joined_ratio - 0.20) * 35), 26, 34))
            elif joined_ratio >= 0.12:
                head_life_relation = "moderate_join"
                split_age = int(np.clip(round(21 + (joined_ratio - 0.10) * 32), 22, 27))
            else:
                head_life_relation = "slight_join"
                split_age = 20
        elif len(p_head) > 0 and len(p_life) > 0:
            start_dist = float(np.linalg.norm(p_head[0] - p_life[0])) / palm_w
            if start_dist >= 0.14:
                joined_ratio = 0.0
                head_life_relation = "wide_separated"
                split_age = 17
                is_chuan_palm = True
            elif start_dist >= 0.07:
                joined_ratio = 0.0
                head_life_relation = "separated"
                split_age = 18
                is_chuan_palm = True
            else:
                joined_ratio = 0.05
                head_life_relation = "slight_join"
                split_age = 20

    is_simian_line = bool(
        heart_ids and head_ids and (heart_ids == head_ids or len(heart_ids & head_ids) >= max(len(heart_ids), len(head_ids)))
    )
    if is_simian_line:
        head_life_relation = "simian"
        is_chuan_palm = False

    # Compute mid-palm vertical y references for Head and Heart lines (for Tian-Ren gap & Fate timing)
    mid_x = float(alignment.landmarks_roi[MIDDLE_MCP, 0])
    head_y_mid: float | None = None
    heart_y_mid: float | None = None
    if "head_line" in stitched_cache and len(stitched_cache["head_line"][0]) >= 2:
        ph = stitched_cache["head_line"][0]
        head_y_mid = float(ph[int(np.argmin(np.abs(ph[:, 0] - mid_x))), 1])
    if "heart_line" in stitched_cache and len(stitched_cache["heart_line"][0]) >= 2:
        pht = stitched_cache["heart_line"][0]
        heart_y_mid = float(pht[int(np.argmin(np.abs(pht[:, 0] - mid_x))), 1])

    tian_ren_gap_ratio: float | None = None
    mingtang_state = "balanced"
    if head_y_mid is not None and heart_y_mid is not None and not is_simian_line:
        gap = max(0.0, head_y_mid - heart_y_mid)
        tian_ren_gap_ratio = round(gap / palm_h, 3)
        if tian_ren_gap_ratio < 0.135:
            mingtang_state = "narrow"
        elif tian_ren_gap_ratio > 0.215:
            mingtang_state = "wide"
        else:
            mingtang_state = "balanced"

    timeline_events: list[TimelineEvent] = []

    # Add head-life independence split event if joined
    if split_age is not None and head_life_relation in ("moderate_join", "long_join"):
        p_head = stitched_cache["head_line"][0]
        split_pt = p_head[min(len(p_head) - 1, max(1, int(len(p_head) * 0.25)))]
        timeline_events.append(
            TimelineEvent(
                line_type="head_line",
                event_type="head_life_split",
                arc_t=0.22,
                age_mid=split_age,
                age_range=_format_age_window(split_age, half_span=2),
                mount_zone=classify_mount_zone(split_pt, alignment),
                note=f"人地合纹脱合（共起点占比 {joined_ratio:.2f}），脱离早年保守路径转向自主决断的窗口",
            )
        )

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
        probs = prob_map[iy, ix]
        clarity = float(probs.mean())

        # Segment clarity across 3 thirds (early / mid / late life progression)
        n_pts = len(probs)
        t1 = max(1, n_pts // 3)
        t2 = max(t1 + 1, (2 * n_pts) // 3)
        early_c = float(probs[:t1].mean())
        mid_c = float(probs[t1:t2].mean()) if t2 > t1 else clarity
        late_c = float(probs[t2:].mean()) if n_pts > t2 else clarity
        if late_c - early_c >= 0.08:
            clarity_trend = "rising"
        elif early_c - late_c >= 0.08:
            clarity_trend = "fading"
        else:
            clarity_trend = "steady"

        other_main_ids = all_main_ids - set(line.segment_ids)
        fork_hits = _find_attached_fork_points(
            line.segment_ids,
            pts_roi,
            topology,
            exclude_seg_ids=other_main_ids,
            exclude_nodes=hl_origin_nodes if key in ("head_line", "life_line") else None,
        )
        forks = len(fork_hits)
        start_mount = classify_mount_zone(pts_roi[0], alignment)
        end_mount = classify_mount_zone(pts_roi[-1], alignment)
        end_zone = _classify_end_zone(key, pts_roi, alignment)

        line.features = LineFeatures(
            norm_length=round(norm_length, 3),
            straight_length=round(norm_straight, 3),
            curvature=round(curvature, 3),
            max_arch_ratio=round(arch_ratio, 3),
            mean_angle_deg=round(mean_angle, 1),
            clarity=round(clarity, 3),
            early_clarity=round(early_c, 3),
            mid_clarity=round(mid_c, 3),
            late_clarity=round(late_c, 3),
            clarity_trend=clarity_trend,
            breaks=breaks,
            forks=forks,
            start_point_norm=(round(float(pts_roi[0, 0]) / s, 3), round(float(pts_roi[0, 1]) / s, 3)),
            end_point_norm=(round(float(pts_roi[-1, 0]) / s, 3), round(float(pts_roi[-1, 1]) / s, 3)),
            start_mount=start_mount,
            end_mount=end_mount,
            end_zone=end_zone,
            head_life_joined_ratio=joined_ratio if key in ("head_line", "life_line") else None,
            head_life_split_age=split_age if key in ("head_line", "life_line") else None,
        )

        # Record localized timeline events (forks & sharp bends) with classical age calculation
        for fpt, ft in fork_hits[:2]:
            # Avoid duplicating the head-life start fork if already recorded as head_life_split
            if key in ("head_line", "life_line") and ft < 0.25 and shared_hl:
                continue
            age_m = _estimate_age_on_line(key, fpt, ft, alignment, head_y_mid, heart_y_mid)
            timeline_events.append(
                TimelineEvent(
                    line_type=key,  # type: ignore[arg-type]
                    event_type="fork",
                    arc_t=round(ft, 2),
                    age_mid=age_m,
                    age_range=_format_age_window(age_m, half_span=2),
                    mount_zone=classify_mount_zone(fpt, alignment),
                    note=f"{key} 在弧长 {int(ft*100)}% 处出现分支交汇，对应阶段变动或方向拓展",
                )
            )

        infl = _find_major_inflection(pts_roi)
        if infl is not None and key in ("life_line", "head_line", "fate_line"):
            ipt, it, ideg = infl
            age_m = _estimate_age_on_line(key, ipt, it, alignment, head_y_mid, heart_y_mid)
            timeline_events.append(
                TimelineEvent(
                    line_type=key,  # type: ignore[arg-type]
                    event_type="inflection",
                    arc_t=round(it, 2),
                    age_mid=age_m,
                    age_range=_format_age_window(age_m, half_span=2),
                    mount_zone=classify_mount_zone(ipt, alignment),
                    note=f"{key} 在弧长 {int(it*100)}% 处走势明显转折（弯角 {int(ideg)}°），暗示心境或生活重心转换",
                )
            )

        # Anchor Fate Line 35 / 50 crossing milestones explicitly when present
        if key == "fate_line":
            y_min, y_max = float(pts_roi[:, 1].min()), float(pts_roi[:, 1].max())
            if head_y_mid is not None and y_min <= head_y_mid <= y_max:
                timeline_events.append(
                    TimelineEvent(
                        line_type="fate_line",
                        event_type="fate_cross",
                        arc_t=0.5,
                        age_mid=35,
                        age_range="33–37岁",
                        mount_zone="明堂中宫（玉柱穿人纹）",
                        note="事业线穿透智慧线（35岁经典流年交点），主中年事业定型或由思维转变带动跃升",
                    )
                )
            if heart_y_mid is not None and y_min <= heart_y_mid <= y_max:
                timeline_events.append(
                    TimelineEvent(
                        line_type="fate_line",
                        event_type="fate_cross",
                        arc_t=0.8,
                        age_mid=50,
                        age_range="48–52岁",
                        mount_zone="离宫下缘（玉柱穿天纹）",
                        note="事业线延展穿透感情线（50岁经典流年交点），主中晚年事业续航力强、声望渐稳",
                    )
                )

    # Deduplicate close age events on the same line and sort chronologically
    timeline_events.sort(key=lambda e: e.age_mid)
    deduped: list[TimelineEvent] = []
    for ev in timeline_events:
        if any(d.line_type == ev.line_type and abs(d.age_mid - ev.age_mid) <= 3 for d in deduped):
            continue
        deduped.append(ev)

    total_main = sum(
        1 for k in ("heart_line", "head_line", "life_line") if k in lines and lines[k].detected
    )

    return PalmGlobalFeatures(
        tian_ren_gap_ratio=tian_ren_gap_ratio,
        mingtang_state=mingtang_state,
        is_simian_line=is_simian_line,
        is_chuan_palm=is_chuan_palm,
        head_life_relation=head_life_relation,
        total_detected_main=total_main,
        auxiliary_line_count=other_lines_count,
        hand_role_note=_compute_hand_role_note(alignment.handedness, profile),
        timeline_events=deduped[:6],
    )
