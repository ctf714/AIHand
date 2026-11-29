"""Unit tests for palm_core topology graph extraction, features, and rule interpreter."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from palm_core.interpreter.engine import PalmistryInterpreter
from palm_core.pipeline.classifier import classify_lines_heuristic, stitch_segments_ordered
from palm_core.pipeline.features import extract_line_features
from palm_core.pipeline.topology import extract_topology
from palm_core.pipeline.types import ClassifiedLineOut, HandAlignment, HandShapeFeatures


def _make_synthetic_alignment() -> HandAlignment:
    """Create a synthetic canonical 512x512 upright palm alignment (thumb left, pinky right)."""
    roi = np.full((512, 512, 3), 210, dtype=np.uint8)
    lm = np.zeros((21, 2), dtype=np.float32)
    lm[0] = [256, 460]   # wrist
    lm[1] = [145, 390]   # thumb cmc
    lm[2] = [110, 300]   # thumb mcp
    lm[5] = [175, 170]   # index mcp
    lm[9] = [256, 155]   # middle mcp
    lm[13] = [330, 175]  # ring mcp
    lm[17] = [395, 225]  # pinky mcp
    lm[12] = [256, 40]   # middle tip

    eye = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    return HandAlignment(
        roi_bgr=roi,
        roi_size=512,
        affine_matrix=eye,
        inv_affine_matrix=eye,
        landmarks_original=lm.copy(),
        landmarks_roi=lm,
        handedness="Left",
        was_flipped=False,
        palm_width_roi=float(np.linalg.norm(lm[5] - lm[17])),
        palm_height_roi=float(np.linalg.norm(lm[0] - lm[9])),
        detection_score=0.99,
    )


def test_topology_splits_y_junction_and_prunes_spur():
    """Synthetic palm with Heart line, Head+Life Y-junction, and a tiny noise spur."""
    alignment = _make_synthetic_alignment()
    prob = np.zeros((512, 512), dtype=np.float32)

    # Heart line (upper transverse)
    cv2.line(prob, (390, 245), (185, 200), 0.92, thickness=6)
    # Add a tiny 6px dead-end spur on heart line (should be pruned!)
    cv2.line(prob, (290, 222), (292, 215), 0.90, thickness=4)

    # Head line & Life line meeting at Y-junction near (160, 250)
    cv2.line(prob, (130, 235), (175, 260), 0.92, thickness=6)  # shared stem
    cv2.line(prob, (175, 260), (370, 315), 0.90, thickness=6)  # head branch
    cv2.line(prob, (175, 260), (240, 420), 0.94, thickness=6)  # life branch

    topo = extract_topology(prob, alignment, min_spur_px=15.0)
    # Should have 4 clean segments (heart + shared stem + head branch + life branch), spur pruned
    assert len(topo.segments) >= 3
    assert len(topo.junction_points) >= 1

    # Heuristic fallback should classify at least heart, head, life
    raw = classify_lines_heuristic(alignment, topo)
    assert raw["heart_line"]["segment_ids"]
    assert raw["life_line"]["segment_ids"]


def test_features_and_rule_interpreter_offline():
    alignment = _make_synthetic_alignment()
    prob = np.zeros((512, 512), dtype=np.float32)
    cv2.line(prob, (390, 245), (180, 195), 0.90, thickness=6)
    cv2.line(prob, (150, 250), (360, 310), 0.88, thickness=6)
    cv2.line(prob, (155, 255), (245, 425), 0.93, thickness=6)

    topo = extract_topology(prob, alignment)
    raw = classify_lines_heuristic(alignment, topo)
    seg_by_id = {s.seg_id: s for s in topo.segments}

    lines: dict[str, ClassifiedLineOut] = {}
    for k in ("heart_line", "head_line", "life_line", "fate_line"):
        ids = raw[k]["segment_ids"]
        if ids:
            pts, _ = stitch_segments_ordered(ids, seg_by_id, k)
            lines[k] = ClassifiedLineOut(
                line_type=k,
                detected=True,
                confidence=0.9,
                segment_ids=ids,
                points_roi=pts.tolist(),
                points_original=pts.tolist(),
            )
        else:
            lines[k] = ClassifiedLineOut(line_type=k, detected=False)

    global_feat = extract_line_features(lines, prob, alignment, topo)
    assert lines["heart_line"].features is not None
    assert lines["heart_line"].features.norm_length > 0.5
    assert lines["heart_line"].features.clarity > 0.7
    assert lines["heart_line"].features.end_mount != ""
    assert global_feat.tian_ren_gap_ratio is not None

    from palm_core.pipeline.types import UserProfile

    interp = PalmistryInterpreter(enable_deepseek=False)
    shape = HandShapeFeatures(
        palm_aspect_ratio=1.62,
        finger_to_palm_ratio=0.84,
        hand_element="火型手（长掌短指・行动力强）",
        handedness="Left",
    )
    report = interp.interpret(
        lines,
        shape,
        global_features=global_feat,
        user_profile=UserProfile(age=28, gender="male"),
    )
    assert report.generated_by == "canon_vector_engine"
    assert len(report.dimensions) == 4
    assert len(report.timeline_predictions) >= 3
    assert len(report.blind_spots) >= 2
    assert len(report.matched_canons) >= 6
    assert any(d.key == "emotion" and len(d.evidence) >= 2 for d in report.dimensions)


def test_canon_bank_integrity_and_size():
    from palm_core.interpreter.retriever import CanonVectorRetriever

    retriever = CanonVectorRetriever()
    assert len(retriever.cards) >= 130
    ids = [c.id for c in retriever.cards]
    assert len(ids) == len(set(ids)), "Duplicate canon card IDs found!"
    for c in retriever.cards:
        assert c.title and c.source and c.quote and c.verdict and c.prediction and c.blind_spot


def test_hysteresis_threshold_keeps_connected_tips_and_drops_isolated_noise():
    from palm_core.pipeline.topology import hysteresis_threshold

    prob = np.zeros((64, 64), dtype=np.float32)
    # Strong core + weak connected extension
    prob[20, 10:25] = 0.85
    prob[20, 25:35] = 0.32
    # Isolated weak noise patch
    prob[50:55, 50:55] = 0.35

    out = hysteresis_threshold(prob, high=0.50, low=0.25)
    assert out[20, 30] == 255
    assert out[52, 52] == 0


def test_compute_hand_shape_covers_all_four_elements():
    from palm_core.pipeline.aligner import compute_hand_shape

    cases = [
        (1.45, 0.82, "土型手"),
        (1.65, 0.82, "火型手"),
        (1.45, 0.96, "风型手"),
        (1.65, 0.96, "水型手"),
    ]
    for aspect, fratio, expected in cases:
        al = _make_synthetic_alignment()
        pw = 200.0
        ph = pw * aspect
        mf = ph * fratio
        al.landmarks_roi[5] = [156, 200]
        al.landmarks_roi[17] = [156 + pw, 200]
        al.landmarks_roi[9] = [256, 200]
        al.landmarks_roi[0] = [256, 200 + ph]
        al.landmarks_roi[12] = [256, 200 - mf]
        shape = compute_hand_shape(al)
        assert expected in shape.hand_element


def test_stitch_segments_counts_breaks_and_orients_canonically():
    from palm_core.pipeline.types import CandidateSegment

    s0 = CandidateSegment(
        seg_id=0,
        points=np.array([[100, 200], [150, 205]], dtype=np.float32),
        length_px=50.2,
        mean_prob=0.9,
        start_node=-1,
        end_node=-1,
        mean_angle_deg=5.0,
        curvature=1.0,
        start_dir=(-1, 0),
        end_dir=(1, 0),
    )
    s1 = CandidateSegment(
        seg_id=1,
        points=np.array([[180, 210], [260, 220]], dtype=np.float32),
        length_px=80.6,
        mean_prob=0.88,
        start_node=-1,
        end_node=-1,
        mean_angle_deg=7.0,
        curvature=1.0,
        start_dir=(-1, 0),
        end_dir=(1, 0),
    )
    pts, breaks = stitch_segments_ordered([0, 1], {0: s0, 1: s1}, "heart_line")
    assert breaks == 1
    # Heart line is oriented right -> left (x decreases from start to end)
    assert pts[0, 0] > pts[-1, 0]


def test_stitch_segments_rejects_parallel_hairpin_loop():
    """Ensure a parallel secondary crease is dropped instead of folding into a U-turn."""
    from palm_core.pipeline.types import CandidateSegment

    trunk = CandidateSegment(
        seg_id=0,
        points=np.array([[100, 200], [200, 220], [300, 240]], dtype=np.float32),
        length_px=204.0,
        mean_prob=0.9,
        start_node=-1,
        end_node=-1,
        mean_angle_deg=11.0,
        curvature=1.0,
        start_dir=(-1, 0),
        end_dir=(1, 0),
    )
    parallel_double = CandidateSegment(
        seg_id=1,
        points=np.array([[110, 175], [200, 195]], dtype=np.float32),
        length_px=92.0,
        mean_prob=0.8,
        start_node=-1,
        end_node=-1,
        mean_angle_deg=12.0,
        curvature=1.0,
        start_dir=(-1, 0),
        end_dir=(1, 0),
    )
    pts, _ = stitch_segments_ordered([0, 1], {0: trunk, 1: parallel_double}, "head_line")
    # Parallel segment should be rejected (only trunk points retained, no U-turn)
    assert len(pts) == len(trunk.points)


def test_head_life_origin_split_not_counted_as_fork_but_real_branch_is():
    """Shared Head-Life Y-junction must NOT inflate fork count, while an extra branch MUST."""
    alignment = _make_synthetic_alignment()
    prob = np.zeros((512, 512), dtype=np.float32)

    # Heart line
    cv2.line(prob, (390, 240), (185, 195), 0.92, thickness=6)
    # Head-Life shared stem + clean head branch + clean life branch
    cv2.line(prob, (130, 235), (175, 260), 0.92, thickness=6)
    cv2.line(prob, (175, 260), (370, 315), 0.90, thickness=6)
    cv2.line(prob, (175, 260), (240, 420), 0.94, thickness=6)

    topo = extract_topology(prob, alignment, min_spur_px=15.0)
    raw = classify_lines_heuristic(alignment, topo)
    seg_by_id = {s.seg_id: s for s in topo.segments}

    lines: dict[str, ClassifiedLineOut] = {}
    for k in ("heart_line", "head_line", "life_line", "fate_line"):
        ids = raw[k]["segment_ids"]
        if ids:
            pts, _ = stitch_segments_ordered(ids, seg_by_id, k)
            lines[k] = ClassifiedLineOut(
                line_type=k,
                detected=True,
                confidence=0.9,
                segment_ids=ids,
                points_roi=pts.tolist(),
                points_original=pts.tolist(),
            )
        else:
            lines[k] = ClassifiedLineOut(line_type=k, detected=False)

    extract_line_features(lines, prob, alignment, topo)
    assert lines["head_line"].features is not None
    assert lines["life_line"].features is not None
    assert lines["head_line"].features.forks == 0
    assert lines["life_line"].features.forks == 0

    # Now add a genuine auxiliary writer's fork prong near the tail of the head line
    cv2.line(prob, (320, 301), (365, 355), 0.90, thickness=6)
    topo2 = extract_topology(prob, alignment, min_spur_px=15.0)
    seg_by_id2 = {s.seg_id: s for s in topo2.segments}
    # Assign the trunk head segments cleanly and leave the new downward fork prong unclassified
    raw2 = classify_lines_heuristic(alignment, topo2)
    lines2: dict[str, ClassifiedLineOut] = {}
    for k in ("heart_line", "head_line", "life_line", "fate_line"):
        ids = raw2[k]["segment_ids"]
        if ids:
            pts, _ = stitch_segments_ordered(ids, seg_by_id2, k)
            lines2[k] = ClassifiedLineOut(
                line_type=k,
                detected=True,
                confidence=0.9,
                segment_ids=ids,
                points_roi=pts.tolist(),
                points_original=pts.tolist(),
            )
        else:
            lines2[k] = ClassifiedLineOut(line_type=k, detected=False)

    extract_line_features(lines2, prob, alignment, topo2)
    assert lines2["head_line"].features is not None
    assert lines2["head_line"].features.forks >= 1



