"""Stage 3A: Skeletonization, junction clustering, spur pruning, and topology graph extraction.

Key engineering refinements over naive pixel-neighbor splitting:
1. Restricts predictions to the anatomically valid palm interior mask (derived from MediaPipe landmarks).
2. Uses hysteresis thresholding (high=0.50, low=0.25) to retain faint line tips without background noise.
3. Clusters 8-connected junction pixels into single junction super-nodes (avoiding phantom triangles).
4. Iteratively prunes short dead-end skeletonization spurs and contracts degree-2 nodes so clean lines
   remain intact while true Y/X crossings split cleanly into atomic candidate segments.
5. Computes junction collinearity scores and nearby endpoint gap-compatibility links for downstream
   DeepSeek / geometric main-line classification.
"""

from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np
from skimage.morphology import skeletonize

from palm_core.pipeline.aligner import (
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    THUMB_CMC,
    THUMB_MCP,
    WRIST,
)
from palm_core.pipeline.types import CandidateSegment, HandAlignment, TopologyResult

NEIGHBORS_8 = [
    (-1, -1), (0, -1), (1, -1),
    (-1, 0),           (1, 0),
    (-1, 1),  (0, 1),  (1, 1),
]


def build_palm_interior_mask(alignment: HandAlignment, margin_ratio: float = 0.22) -> np.ndarray:
    """Build a generous convex mask covering the palm crease region (excluding fingers)."""
    h = w = alignment.roi_size
    lm = alignment.landmarks_roi

    # Core palm polygon anchors
    anchor_ids = [WRIST, THUMB_CMC, THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]
    pts = lm[anchor_ids].copy()

    # Slightly expand outward around palm centroid so ulnar/radial edges are never clipped
    center = pts.mean(axis=0)
    expanded = []
    for idx, pt in zip(anchor_ids, pts):
        vec = pt - center
        # Less upward expansion past finger MCPs so finger base creases stay out
        if idx in (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP):
            scale = 1.08
        elif idx == WRIST:
            scale = 1.12
        else:
            scale = 1.0 + margin_ratio
        expanded.append(center + vec * scale)

    poly = np.array(expanded, dtype=np.int32)
    hull = cv2.convexHull(poly)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    # Mild dilation for safety on palm sides
    k = max(5, int(alignment.palm_width_roi * 0.06) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.dilate(mask, kernel, iterations=1)
    return mask


def hysteresis_threshold(prob_map: np.ndarray, high: float = 0.50, low: float = 0.25) -> np.ndarray:
    """Keep pixels >= low only if 8-connected to at least one pixel >= high."""
    strong = (prob_map >= high).astype(np.uint8)
    weak = (prob_map >= low).astype(np.uint8)
    if strong.sum() == 0:
        return np.zeros_like(strong, dtype=np.uint8)

    num_labels, labels = cv2.connectedComponents(weak, connectivity=8)
    keep_labels = np.unique(labels[strong > 0])
    keep_labels = keep_labels[keep_labels > 0]
    out = np.isin(labels, keep_labels).astype(np.uint8) * 255
    return out


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts.astype(np.float32), axis=0)
    return float(np.sqrt((diffs ** 2).sum(axis=1)).sum())


def _end_tangent(pts: np.ndarray, at_start: bool, span: int = 12) -> tuple[float, float]:
    """Outward-pointing unit tangent vector at start or end of a polyline."""
    if len(pts) < 2:
        return (1.0, 0.0)
    k = min(span, len(pts) - 1)
    if at_start:
        v = pts[0] - pts[k]
    else:
        v = pts[-1] - pts[-1 - k]
    norm = float(np.linalg.norm(v))
    if norm < 1e-6:
        return (1.0, 0.0)
    return (float(v[0] / norm), float(v[1] / norm))


def _trace_chain(pixels: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """Order an 8-connected 1-pixel chain from one endpoint to the other."""
    if len(pixels) <= 1:
        return list(pixels)

    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for x, y in pixels:
        nbs = []
        for dx, dy in NEIGHBORS_8:
            nb = (x + dx, y + dy)
            if nb in pixels:
                nbs.append(nb)
        adj[(x, y)] = nbs

    endpoints = [p for p, nbs in adj.items() if len(nbs) <= 1]
    start = min(endpoints) if endpoints else min(pixels)

    # BFS / greedy walk prioritizing unvisited neighbors (preferring 4-connected steps when tied)
    ordered = [start]
    visited = {start}
    cur = start
    while True:
        cands = [nb for nb in adj[cur] if nb not in visited]
        if not cands:
            break
        # Prefer closest step (Manhattan 1 before diagonal 2)
        cands.sort(key=lambda p: abs(p[0] - cur[0]) + abs(p[1] - cur[1]))
        nxt = cands[0]
        ordered.append(nxt)
        visited.add(nxt)
        cur = nxt

    return ordered


def _extract_raw_graph(
    skel: np.ndarray,
) -> tuple[list[dict], dict[int, tuple[float, float]]]:
    """Extract junction clusters and ordered pixel chains connecting them."""
    ys, xs = np.where(skel > 0)
    skel_set = set(zip(xs.tolist(), ys.tolist()))
    if not skel_set:
        return [], {}

    # 1. Identify junction pixels (8-degree >= 3)
    junc_pixels: set[tuple[int, int]] = set()
    for x, y in skel_set:
        deg = sum(1 for dx, dy in NEIGHBORS_8 if (x + dx, y + dy) in skel_set)
        if deg >= 3:
            junc_pixels.add((x, y))

    # 2. Cluster adjacent junction pixels into single junction super-nodes
    junc_node_of_pixel: dict[tuple[int, int], int] = {}
    junc_centroids: dict[int, tuple[float, float]] = {}
    visited_j: set[tuple[int, int]] = set()
    next_node_id = 0

    for jp in sorted(junc_pixels):
        if jp in visited_j:
            continue
        cluster = []
        q = deque([jp])
        visited_j.add(jp)
        while q:
            cx, cy = q.popleft()
            cluster.append((cx, cy))
            for dx, dy in NEIGHBORS_8:
                nb = (cx + dx, cy + dy)
                if nb in junc_pixels and nb not in visited_j:
                    visited_j.add(nb)
                    q.append(nb)
        nid = next_node_id
        next_node_id += 1
        for p in cluster:
            junc_node_of_pixel[p] = nid
        junc_centroids[nid] = (
            float(np.mean([p[0] for p in cluster])),
            float(np.mean([p[1] for p in cluster])),
        )

    # 3. Connected components of non-junction pixels form clean atomic edges
    branch_pixels = skel_set - junc_pixels
    visited_b: set[tuple[int, int]] = set()
    edges: list[dict] = []

    for bp in sorted(branch_pixels):
        if bp in visited_b:
            continue
        comp: set[tuple[int, int]] = set()
        q = deque([bp])
        visited_b.add(bp)
        while q:
            cx, cy = q.popleft()
            comp.add((cx, cy))
            for dx, dy in NEIGHBORS_8:
                nb = (cx + dx, cy + dy)
                if nb in branch_pixels and nb not in visited_b:
                    visited_b.add(nb)
                    q.append(nb)

        chain = _trace_chain(comp)
        if len(chain) < 2:
            continue

        def _touching_junction(pt: tuple[int, int]) -> int:
            for dx, dy in NEIGHBORS_8:
                nb = (pt[0] + dx, pt[1] + dy)
                if nb in junc_node_of_pixel:
                    return junc_node_of_pixel[nb]
            return -1

        start_j = _touching_junction(chain[0])
        end_j = _touching_junction(chain[-1])

        # Extend endpoints to junction centroids for visual continuity
        pts = [list(p) for p in chain]
        if start_j >= 0:
            pts.insert(0, list(junc_centroids[start_j]))
        if end_j >= 0:
            pts.append(list(junc_centroids[end_j]))

        edges.append(
            {
                "points": np.array(pts, dtype=np.float32),
                "start_node": start_j,
                "end_node": end_j,
            }
        )

    return edges, junc_centroids


def _prune_spurs_and_contract(
    edges: list[dict],
    min_spur_px: float = 16.0,
) -> list[dict]:
    """Iteratively remove short dead-end twigs at junctions and merge degree-2 junctions."""
    cur_edges = [dict(e) for e in edges]

    for _ in range(5):
        changed = False
        # Remove short spurs (one end free=-1, other end attached to a junction)
        kept = []
        for e in cur_edges:
            length = _polyline_length(e["points"])
            is_spur = (e["start_node"] == -1) ^ (e["end_node"] == -1)
            is_tiny_loop = (e["start_node"] >= 0 and e["start_node"] == e["end_node"] and length < min_spur_px * 1.5)
            if (is_spur and length < min_spur_px) or is_tiny_loop:
                changed = True
                continue
            kept.append(e)
        cur_edges = kept

        # Contract any junction node now having degree == 2
        node_to_edge_idxs: dict[int, list[int]] = {}
        for idx, e in enumerate(cur_edges):
            if e["start_node"] >= 0:
                node_to_edge_idxs.setdefault(e["start_node"], []).append(idx)
            if e["end_node"] >= 0 and e["end_node"] != e["start_node"]:
                node_to_edge_idxs.setdefault(e["end_node"], []).append(idx)

        merged_any = False
        for nid, eidxs in node_to_edge_idxs.items():
            if len(eidxs) == 2:
                i1, i2 = eidxs
                e1, e2 = cur_edges[i1], cur_edges[i2]
                p1, p2 = e1["points"], e2["points"]

                # Orient p1 so nid is at its END, and p2 so nid is at its START
                if e1["start_node"] == nid:
                    p1 = p1[::-1]
                    new_start = e1["end_node"]
                else:
                    new_start = e1["start_node"]

                if e2["end_node"] == nid:
                    p2 = p2[::-1]
                    new_end = e2["start_node"]
                else:
                    new_end = e2["end_node"]

                merged_pts = np.vstack([p1, p2[1:]]) if len(p2) > 1 else p1
                merged_edge = {
                    "points": merged_pts,
                    "start_node": new_start,
                    "end_node": new_end,
                }
                cur_edges = [
                    e for k, e in enumerate(cur_edges) if k not in (i1, i2)
                ] + [merged_edge]
                merged_any = True
                changed = True
                break  # restart indexing cleanly

        if not changed and not merged_any:
            break

    return cur_edges


def _smooth_polyline(pts: np.ndarray, window: int = 5) -> np.ndarray:
    if len(pts) <= window:
        return pts.astype(np.float32)
    out = pts.astype(np.float32).copy()
    half = window // 2
    for i in range(1, len(pts) - 1):
        lo = max(0, i - half)
        hi = min(len(pts), i + half + 1)
        out[i] = pts[lo:hi].mean(axis=0)
    return out


def extract_topology(
    prob_map: np.ndarray,
    alignment: HandAlignment,
    high_thresh: float = 0.48,
    low_thresh: float = 0.18,
    min_spur_px: float = 18.0,
    min_segment_px: float = 18.0,
    max_gap_px: float = 65.0,
) -> TopologyResult:
    """Extract clean atomic palm-line candidate segments and topology graph."""
    palm_mask = build_palm_interior_mask(alignment)
    masked_prob = prob_map * (palm_mask.astype(np.float32) / 255.0)

    binary = hysteresis_threshold(masked_prob, high=high_thresh, low=low_thresh)

    # Gentle morphological close to seal 1-2px micro-cracks before thinning
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Remove tiny noise specks
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean_bin = np.zeros_like(binary)
    for cid in range(1, num_cc):
        if stats[cid, cv2.CC_STAT_AREA] >= 24:
            clean_bin[labels == cid] = 255

    skel_bool = skeletonize(clean_bin > 0)
    skel = (skel_bool.astype(np.uint8)) * 255

    raw_edges, junc_centroids = _extract_raw_graph(skel)
    pruned_edges = _prune_spurs_and_contract(raw_edges, min_spur_px=min_spur_px)

    # Filter out short isolated dust segments and build CandidateSegment objects
    lm = alignment.landmarks_roi
    anchor_landmarks = {
        "wrist": lm[WRIST],
        "thumb_mcp": lm[THUMB_MCP],
        "index_mcp": lm[INDEX_MCP],
        "middle_mcp": lm[MIDDLE_MCP],
        "ring_mcp": lm[RING_MCP],
        "pinky_mcp": lm[PINKY_MCP],
    }

    # Sort longest first so seg_id 0, 1, 2... correspond to the most prominent lines
    pruned_edges.sort(key=lambda e: _polyline_length(e["points"]), reverse=True)

    segments: list[CandidateSegment] = []
    used_nodes: set[int] = set()
    h, w = prob_map.shape[:2]

    for edge in pruned_edges:
        pts = _smooth_polyline(edge["points"], window=5)
        length = _polyline_length(pts)
        # Keep slightly shorter segments if they connect two junctions (bridge between X/Y crossings)
        is_bridge = edge["start_node"] >= 0 and edge["end_node"] >= 0
        if length < (min_segment_px * 0.6 if is_bridge else min_segment_px):
            continue

        # Normalize direction: left-to-right (or top-to-bottom if nearly vertical)
        if abs(pts[-1, 0] - pts[0, 0]) >= abs(pts[-1, 1] - pts[0, 1]):
            if pts[0, 0] > pts[-1, 0]:
                pts = pts[::-1].copy()
                edge["start_node"], edge["end_node"] = edge["end_node"], edge["start_node"]
        else:
            if pts[0, 1] > pts[-1, 1]:
                pts = pts[::-1].copy()
                edge["start_node"], edge["end_node"] = edge["end_node"], edge["start_node"]

        # Sample mean probability along polyline
        ix = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
        iy = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        mean_prob = float(prob_map[iy, ix].mean())

        straight = float(np.linalg.norm(pts[-1] - pts[0]))
        curvature = float(length / max(straight, 1e-3))
        dx, dy = float(pts[-1, 0] - pts[0, 0]), float(pts[-1, 1] - pts[0, 1])
        mean_angle = math.degrees(math.atan2(dy, dx))

        start_dir = _end_tangent(pts, at_start=True)
        end_dir = _end_tangent(pts, at_start=False)

        nearest = {}
        for name, lpt in anchor_landmarks.items():
            dists = np.linalg.norm(pts - lpt[None, :], axis=1)
            nearest[name] = round(float(dists.min()) / max(alignment.palm_width_roi, 1.0), 3)

        seg_id = len(segments)
        if edge["start_node"] >= 0:
            used_nodes.add(edge["start_node"])
        if edge["end_node"] >= 0:
            used_nodes.add(edge["end_node"])

        segments.append(
            CandidateSegment(
                seg_id=seg_id,
                points=pts,
                length_px=round(length, 2),
                mean_prob=round(mean_prob, 3),
                start_node=edge["start_node"],
                end_node=edge["end_node"],
                mean_angle_deg=round(mean_angle, 1),
                curvature=round(curvature, 3),
                start_dir=start_dir,
                end_dir=end_dir,
                nearest_landmarks=nearest,
            )
        )

    # Build adjacency map (segments sharing a junction node)
    adjacency: dict[int, list[int]] = {s.seg_id: [] for s in segments}
    node_map: dict[int, list[int]] = {}
    for s in segments:
        if s.start_node >= 0:
            node_map.setdefault(s.start_node, []).append(s.seg_id)
        if s.end_node >= 0 and s.end_node != s.start_node:
            node_map.setdefault(s.end_node, []).append(s.seg_id)

    for seg_ids in node_map.values():
        for a in seg_ids:
            for b in seg_ids:
                if a != b and b not in adjacency[a]:
                    adjacency[a].append(b)

    # Compute proximity + directional continuation links for free/nearby endpoints
    proximity_links: list[dict] = []
    for i in range(len(segments)):
        si = segments[i]
        ends_i = [(si.points[0], si.start_dir, "start"), (si.points[-1], si.end_dir, "end")]
        for j in range(i + 1, len(segments)):
            sj = segments[j]
            if sj.seg_id in adjacency[si.seg_id]:
                continue
            ends_j = [(sj.points[0], sj.start_dir, "start"), (sj.points[-1], sj.end_dir, "end")]
            best_link = None
            for pi, di, tag_i in ends_i:
                for pj, dj, tag_j in ends_j:
                    gap_vec = pj - pi
                    dist = float(np.linalg.norm(gap_vec))
                    if dist < 2.0 or dist > max_gap_px:
                        continue
                    unit_gap = gap_vec / dist
                    # Check both outward tangents point toward each other across the gap
                    align_i = float(di[0] * unit_gap[0] + di[1] * unit_gap[1])
                    align_j = float(dj[0] * (-unit_gap[0]) + dj[1] * (-unit_gap[1]))
                    if align_i > 0.45 and align_j > 0.45:
                        score = round(0.5 * (align_i + align_j), 3)
                        if best_link is None or dist < best_link["dist_px"]:
                            best_link = {
                                "seg_a": si.seg_id,
                                "seg_b": sj.seg_id,
                                "dist_px": round(dist, 1),
                                "alignment_score": score,
                                "ends": f"{tag_i}-{tag_j}",
                            }
            if best_link is not None:
                proximity_links.append(best_link)

    junction_points = [junc_centroids[nid] for nid in sorted(used_nodes) if nid in junc_centroids]

    return TopologyResult(
        skeleton=skel,
        segments=segments,
        junction_points=junction_points,
        adjacency=adjacency,
        proximity_links=proximity_links,
    )
