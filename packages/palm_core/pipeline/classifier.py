"""Stage 3B: Main-line classification powered by DeepSeek (Multimodal Vision + JSON)
with deterministic geometric fallback.

How DeepSeek classification works:
1. Renders a crisp numbered overlay image of all extracted candidate segments (0, 1, 2, ...)
   on top of the canonical upright palm ROI (thumb on left, pinky on right, fingers up).
2. Serializes anatomical landmark coordinates + candidate segment geometry + junction adjacency
   + gap-continuation links into compact JSON.
3. Calls DeepSeek (`deepseek-chat`) with BOTH the numbered visual overlay and structured JSON,
   returning strict JSON segment assignments for heart_line, head_line, life_line, and fate_line.
4. Orders and stitches assigned segments tip-to-tip into smooth polylines and maps them back
   to original image coordinates via the exact inverse affine transform.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Any

import cv2
import numpy as np
from openai import OpenAI

from palm_core.config.settings import get_settings
from palm_core.pipeline.aligner import (
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    RING_MCP,
    THUMB_MCP,
    WRIST,
    apply_affine_points,
)
from palm_core.pipeline.types import (
    CandidateSegment,
    ClassifiedLineOut,
    HandAlignment,
    TopologyResult,
)

# High-contrast BGR palette + human-readable names for multimodal binding
PALETTE_BGR = [
    (0, 255, 255),   # 0: yellow
    (255, 100, 255), # 1: magenta_pink
    (0, 255, 100),   # 2: green
    (255, 200, 0),   # 3: cyan
    (60, 120, 255),  # 4: orange
    (255, 80, 140),  # 5: purple
    (120, 255, 220), # 6: mint
    (80, 200, 255),  # 7: gold
    (200, 120, 255), # 8: light_pink
    (255, 255, 120), # 9: light_cyan
    (100, 255, 180), # 10: spring_green
    (180, 180, 255), # 11: salmon
]

PALETTE_NAMES = [
    "yellow",
    "magenta_pink",
    "green",
    "cyan",
    "orange",
    "purple",
    "mint",
    "gold",
    "light_pink",
    "light_cyan",
    "spring_green",
    "salmon",
]

DEEPSEEK_SYSTEM_PROMPT = """你是一位精通手相解剖学与计算机视觉掌纹拓扑分析的专家。
输入是一张已经标准化的手掌正面图（512x512，上面用不同颜色和数字编号标出了所有候选线段）以及对应的候选线段拓扑 JSON（JSON 中的 color 字段与图中线段颜色严格一一对应）。

【坐标系规范（绝对成立，已统一左右手镜像）】：
- 手指向上（y 较小），手腕向下（y 较大）；
- 大拇指永远在左侧（x 较小，T 点附近），小指永远在右侧（x 较大，P 点附近）；
- 坐标均已归一化到 [0, 1] x [0, 1]；
- 关键解剖标记：W=手腕(0), T=拇指根(2), I=食指根(5), M=中指根(9), R=无名指根(13), P=小指根(17)。

【四大主线解剖学定义与严格区分规则】：
1. heart_line（感情线）：
   - 永远是掌心**最上方、最靠近 I-M-R-P 四指根部**的那条横向/微上扬主线，起于右侧小指侧边缘（P 下方），向左延伸至 M 或 I 下方（y≈0.24~0.50）。
   - **关键区分**：只要掌心上部存在独立于虎口主干之外的最上方横线，那条最上方的线就是 heart_line！切勿把从左侧虎口起点的智慧线误标为 heart_line。
2. head_line（智慧线）：
   - 位于感情线正下方，通常起于左侧虎口区（T 与 I 之间，常与生命线共用起始主干段），向右或向右下斜穿掌心（y≈0.36~0.68）。
3. life_line（生命线）：
   - 永远是**最靠左侧、最贴近大拇指根 T 与大鱼际外缘**、向下朝手腕 W 弧形延伸的主线（x≈0.18~0.56）。
   - 如果下掌出现两条向下延伸的线，**更靠左侧（x 更小、紧邻 T）的是 life_line**，偏掌心中部或靠右的竖直线才是 fate_line 或支线。
   - 如果生命线在局部轻微断开（例如上半段与下半段未连接），只要下半段位于左下半掌环绕大鱼际朝向手腕 W，仍属于 life_line，请将构成生命线的连续分段一并放入 `life_line.segment_ids`（不要误判为 fate_line）。
4. fate_line（事业线，严格可选，多数手掌可能没有）：
   - 必须位于掌心中部偏竖直走向、朝中指 M 上行（且位于生命线右侧）。
   - **严禁**将位于智慧线下方与智慧线平行的斜向副纹、或位于大鱼际左侧的断续生命线误判为事业线；不确定时留空 `segment_ids: []` 并归入 `other_lines`。

【核心拓扑与单路径规则（务必严格遵守）】：
- **单路径原则（极重要）**：每条主线的 `segment_ids` 必须首尾衔接构成**一条单一、平滑、无回折、无分叉**的主干路径！
  - 如果某条主线旁边存在平行重影/双层副纹，或挂着一条短分叉支线，**只选最核心的一条主干段**，把平行副纹和短支线放入 `other_lines`，绝对不要把平行双线或分叉支线同时塞进同一条主线的 `segment_ids` 中！
- 如果生命线和智慧线在虎口处共用同一段起始主干，允许该共起点 `seg_id` 同时出现在 `head_line` 和 `life_line` 中。
- 只能使用输入中真实存在的整数 `seg_id`，绝对不要编造编号。
- 严格输出合法 JSON：
{
  "heart_line": {"segment_ids": [1], "confidence": 0.95, "reason": "简短中文理由"},
  "head_line": {"segment_ids": [3, 0], "confidence": 0.92, "reason": "简短中文理由"},
  "life_line": {"segment_ids": [3, 2], "confidence": 0.94, "reason": "简短中文理由"},
  "fate_line": {"segment_ids": [], "confidence": 0.0, "reason": "未检测到明显竖直事业线"},
  "other_lines": [4]
}"""


def render_candidate_overlay(
    alignment: HandAlignment,
    topology: TopologyResult,
) -> np.ndarray:
    """Render high-contrast numbered candidate segments over the canonical Palm ROI."""
    vis = (alignment.roi_bgr.astype(np.float32) * 0.72).astype(np.uint8)
    lm = alignment.landmarks_roi

    # Draw subtle landmark markers
    lm_labels = [
        (WRIST, "W"),
        (THUMB_MCP, "T"),
        (INDEX_MCP, "I"),
        (MIDDLE_MCP, "M"),
        (RING_MCP, "R"),
        (PINKY_MCP, "P"),
    ]
    for idx, tag in lm_labels:
        x, y = int(lm[idx, 0]), int(lm[idx, 1])
        cv2.circle(vis, (x, y), 5, (255, 255, 255), -1)
        cv2.circle(vis, (x, y), 5, (0, 0, 0), 1)
        cv2.putText(
            vis, tag, (x + 7, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA
        )
        cv2.putText(
            vis, tag, (x + 7, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )

    # Draw candidate segments and crisp ID badges
    for seg in topology.segments:
        color = PALETTE_BGR[seg.seg_id % len(PALETTE_BGR)]
        pts_i = np.round(seg.points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts_i], isClosed=False, color=(0, 0, 0), thickness=5, lineType=cv2.LINE_AA)
        cv2.polylines(vis, [pts_i], isClosed=False, color=color, thickness=3, lineType=cv2.LINE_AA)

        mid = seg.points[len(seg.points) // 2]
        mx, my = int(mid[0]), int(mid[1])
        label = str(seg.seg_id)
        cv2.circle(vis, (mx, my), 11, (0, 0, 0), -1)
        cv2.circle(vis, (mx, my), 10, color, 2)
        offset_x = -5 if len(label) == 1 else -9
        cv2.putText(
            vis,
            label,
            (mx + offset_x, my + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return vis


def _build_geometry_payload(
    alignment: HandAlignment,
    topology: TopologyResult,
) -> dict[str, Any]:
    s = float(alignment.roi_size)
    lm = alignment.landmarks_roi

    def _pt(idx: int) -> list[float]:
        return [round(float(lm[idx, 0]) / s, 3), round(float(lm[idx, 1]) / s, 3)]

    segs_json = []
    for seg in topology.segments[:20]:  # cap at top 20 longest segments
        n = len(seg.points)
        sample_idxs = np.linspace(0, n - 1, min(5, n)).astype(int)
        sampled = [
            [round(float(seg.points[k, 0]) / s, 3), round(float(seg.points[k, 1]) / s, 3)]
            for k in sample_idxs
        ]
        segs_json.append(
            {
                "seg_id": seg.seg_id,
                "color": PALETTE_NAMES[seg.seg_id % len(PALETTE_NAMES)],
                "length_norm": round(seg.length_px / max(alignment.palm_width_roi, 1.0), 3),
                "mean_prob": seg.mean_prob,
                "angle_deg": seg.mean_angle_deg,
                "curvature": seg.curvature,
                "sampled_xy": sampled,
                "shared_junction_with": topology.adjacency.get(seg.seg_id, []),
                "nearest_lm_dist": seg.nearest_landmarks,
            }
        )

    return {
        "canonical_note": "thumb_left_pinky_right_fingers_up",
        "landmarks_norm": {
            "W_wrist": _pt(WRIST),
            "T_thumb_mcp": _pt(THUMB_MCP),
            "I_index_mcp": _pt(INDEX_MCP),
            "M_middle_mcp": _pt(MIDDLE_MCP),
            "R_ring_mcp": _pt(RING_MCP),
            "P_pinky_mcp": _pt(PINKY_MCP),
        },
        "segments": segs_json,
        "nearby_aligned_gaps": topology.proximity_links[:20],
    }


def _unit_vec(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    v = b - a
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.array([1.0, 0.0], dtype=np.float32)


def _join_is_smooth(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    span: int = 12,
    min_cos: float = -0.15,
) -> bool:
    """Reject hairpin U-turn joins (folding a parallel line or side fork back onto the trunk)."""
    ka = min(span, len(pts_a) - 1)
    kb = min(span, len(pts_b) - 1)
    if ka < 1 or kb < 1:
        return True
    dir_a = _unit_vec(pts_a[-1 - ka], pts_a[-1])
    dir_b = _unit_vec(pts_b[0], pts_b[kb])
    cos_ab = float(np.dot(dir_a, dir_b))
    if cos_ab < min_cos:
        return False
    # Also ensure the gap vector (if non-zero) moves forward, not sideways/backward onto a parallel stroke
    gap = pts_b[0] - pts_a[-1]
    gap_len = float(np.linalg.norm(gap))
    if gap_len > 12.0:
        gap_dir = gap / gap_len
        if float(np.dot(dir_a, gap_dir)) < 0.20 or float(np.dot(gap_dir, dir_b)) < 0.20:
            return False
    return True


def stitch_segments_ordered(
    seg_ids: list[int],
    seg_by_id: dict[int, CandidateSegment],
    line_type: str,
) -> tuple[np.ndarray, int]:
    """Order and stitch assigned candidate segments tip-to-tip into one non-reversing polyline.

    Safeguards against hairpin U-turns if a parallel crease or fork branch was accidentally included.
    Returns (points_roi (N,2), breaks_count).
    """
    valid = [seg_by_id[sid] for sid in seg_ids if sid in seg_by_id]
    if not valid:
        return np.zeros((0, 2), dtype=np.float32), 0
    if len(valid) == 1:
        pts = valid[0].points.copy()
        return _orient_canonical(pts, line_type), 0

    # Greedy nearest-endpoint chaining starting from the longest segment
    remaining = sorted(valid, key=lambda s: s.length_px, reverse=True)
    chain = remaining.pop(0).points.copy()
    breaks = 0

    while remaining:
        best_idx = -1
        best_dist = float("inf")
        best_mode = 0

        for idx, cand in enumerate(remaining):
            c_pts = cand.points
            # Evaluate all 4 tip-to-tip attachment modes, filtering out hairpin reversals
            options = [
                (0, float(np.linalg.norm(chain[-1] - c_pts[0])), chain, c_pts),
                (1, float(np.linalg.norm(chain[-1] - c_pts[-1])), chain, c_pts[::-1]),
                (2, float(np.linalg.norm(chain[0] - c_pts[-1])), c_pts, chain),
                (3, float(np.linalg.norm(chain[0] - c_pts[0])), c_pts[::-1], chain),
            ]
            for mode, dist, first_p, second_p in options:
                if dist > 95.0:
                    continue
                if not _join_is_smooth(first_p, second_p):
                    continue
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
                    best_mode = mode

        if best_idx < 0:
            # Remaining segments are parallel creases / side forks that cannot join without a U-turn
            break

        nxt = remaining.pop(best_idx).points
        if best_dist > 10.0:
            breaks += 1

        if best_mode == 0:
            chain = np.vstack([chain, nxt])
        elif best_mode == 1:
            chain = np.vstack([chain, nxt[::-1]])
        elif best_mode == 2:
            chain = np.vstack([nxt, chain])
        else:
            chain = np.vstack([nxt[::-1], chain])

    return _orient_canonical(chain, line_type), breaks


def _orient_canonical(pts: np.ndarray, line_type: str) -> np.ndarray:
    """Ensure consistent anatomical start -> end ordering in canonical ROI."""
    if len(pts) < 2:
        return pts
    if line_type == "heart_line":
        # Start on pinky side (right, larger x) -> end toward index/middle (left, smaller x)
        if pts[0, 0] < pts[-1, 0]:
            return pts[::-1].copy()
    elif line_type == "head_line":
        # Start on thumb/index side (left, smaller x) -> end toward pinky side (right, larger x)
        if pts[0, 0] > pts[-1, 0]:
            return pts[::-1].copy()
    elif line_type == "life_line":
        # Start upper-left near thumb-index web (smaller y) -> end downward toward wrist (larger y)
        if pts[0, 1] > pts[-1, 1]:
            return pts[::-1].copy()
    elif line_type == "fate_line":
        # Start lower palm (larger y) -> end upward toward middle finger (smaller y)
        if pts[0, 1] < pts[-1, 1]:
            return pts[::-1].copy()
    return pts


def _simplify_polyline(pts: np.ndarray, epsilon: float = 1.5) -> list[list[float]]:
    if len(pts) == 0:
        return []
    if len(pts) <= 3:
        return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts]
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2).astype(np.float32), epsilon, closed=False)
    flat = approx.reshape(-1, 2)
    return [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in flat]


def classify_lines_heuristic(
    alignment: HandAlignment,
    topology: TopologyResult,
) -> dict[str, dict[str, Any]]:
    """Deterministic anatomical fallback classifier when DeepSeek is unavailable/disabled."""
    s = float(alignment.roi_size)
    lm = alignment.landmarks_roi
    mcp_y = float(np.mean(lm[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP], 1])) / s
    wrist_y = float(lm[WRIST, 1]) / s
    thumb_x = float(lm[THUMB_MCP, 0]) / s
    pinky_x = float(lm[PINKY_MCP, 0]) / s
    web_pt = 0.5 * (lm[THUMB_MCP] + lm[INDEX_MCP]) / s

    best: dict[str, tuple[float, CandidateSegment | None]] = {
        "heart_line": (-1e9, None),
        "head_line": (-1e9, None),
        "life_line": (-1e9, None),
        "fate_line": (-1e9, None),
    }

    for seg in topology.segments:
        pts_n = seg.points / s
        mid = pts_n[len(pts_n) // 2]
        start, end = pts_n[0], pts_n[-1]
        dx = abs(end[0] - start[0])
        dy = abs(end[1] - start[1])
        len_w = seg.length_px / max(alignment.palm_width_roi, 1.0)
        if len_w < 0.15:
            continue

        # 1. Heart line: uppermost horizontal line below MCPs, reaching toward pinky side
        if dx >= dy * 0.7 and mid[1] < mcp_y + 0.25 and max(start[0], end[0]) > 0.55:
            score = len_w * 2.0 + (0.6 - mid[1]) * 3.0 + max(start[0], end[0])
            if score > best["heart_line"][0]:
                best["heart_line"] = (score, seg)

        # 2. Life line: predominantly downward arc on thumb/left half toward wrist
        dist_web = float(np.linalg.norm(pts_n - web_pt[None, :], axis=1).min())
        if mid[0] < 0.58 and dy >= dx * 0.65 and max(start[1], end[1]) > 0.55:
            score = len_w * 2.0 + (0.6 - mid[0]) * 2.0 - dist_web * 2.0
            if score > best["life_line"][0]:
                best["life_line"] = (score, seg)

        # 3. Head line: horizontal/diagonal across middle palm, below heart line
        if dx >= dy * 0.6 and (mcp_y + 0.08) <= mid[1] <= (wrist_y - 0.15):
            score = len_w * 2.2 - abs(mid[1] - (mcp_y + 0.25)) * 3.0 - dist_web
            if score > best["head_line"][0]:
                best["head_line"] = (score, seg)

        # 4. Fate line: vertical line near palm center
        if dy > dx * 1.4 and thumb_x + 0.12 <= mid[0] <= pinky_x - 0.05 and len_w >= 0.3:
            score = len_w * 1.8 - abs(mid[0] - 0.5) * 3.0
            if score > best["fate_line"][0]:
                best["fate_line"] = (score, seg)

    # Deduplicate so Heart, Life, and Head do not collapse onto the same single segment
    used: set[int] = set()
    heart_seg_id: int | None = None
    result: dict[str, dict[str, Any]] = {}
    for key in ("heart_line", "life_line", "head_line", "fate_line"):
        seg = best[key][1]
        if seg is not None and seg.seg_id not in used:
            used.add(seg.seg_id)
            if key == "heart_line":
                heart_seg_id = seg.seg_id
            result[key] = {
                "segment_ids": [seg.seg_id],
                "confidence": round(min(0.85, 0.5 + seg.mean_prob * 0.4), 2),
                "reason": "基于手掌 21 关键点解剖先验几何分类（离线兜底模式）",
            }
        else:
            # For head_line, fall back to the next-best horizontal segment distinct from heart_line
            fallback_seg = None
            if key == "head_line":
                for cand in topology.segments:
                    if cand.seg_id not in used and cand.seg_id != heart_seg_id:
                        fallback_seg = cand
                        break
            if fallback_seg is not None:
                used.add(fallback_seg.seg_id)
                result[key] = {
                    "segment_ids": [fallback_seg.seg_id],
                    "confidence": round(min(0.78, 0.45 + fallback_seg.mean_prob * 0.35), 2),
                    "reason": "基于手掌 21 关键点解剖先验几何分类（离线兜底模式）",
                }
            else:
                result[key] = {"segment_ids": [], "confidence": 0.0, "reason": "未检测到对应主线"}

    result["other_lines"] = [s.seg_id for s in topology.segments if s.seg_id not in used]
    return result


class DeepSeekLineClassifier:
    """Classifies extracted skeleton segments into major palm lines using DeepSeek API."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        enable_deepseek: bool | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.deepseek_api_key
        self.base_url = base_url or settings.deepseek_base_url
        self.model = model or settings.deepseek_model
        self.timeout = timeout or settings.deepseek_timeout
        self.enable_deepseek = (
            settings.enable_deepseek_classifier if enable_deepseek is None else enable_deepseek
        )
        self._client: OpenAI | None = None
        if self.enable_deepseek and self.api_key:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )

    def _call_deepseek(
        self,
        overlay_bgr: np.ndarray,
        geom_payload: dict[str, Any],
    ) -> dict[str, Any]:
        assert self._client is not None
        ok, buf = cv2.imencode(".png", overlay_bgr)
        if not ok:
            raise RuntimeError("Failed to encode candidate overlay PNG")
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii")

        user_text = (
            "以下是规范化手掌图（编号与颜色一一对应）以及候选线段拓扑几何 JSON，"
            "请识别感情线(heart_line)、智慧线(head_line)、生命线(life_line)与可选事业线(fate_line)：\n"
            + json.dumps(geom_payload, ensure_ascii=False)
        )

        # Primary: Multimodal Vision + JSON mode
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": DEEPSEEK_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64_img}"},
                            },
                        ],
                    },
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=600,
            )
            content = resp.choices[0].message.content or ""
            return json.loads(content)
        except Exception:
            # Secondary: Text-only JSON reasoning fallback on DeepSeek
            resp = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": DEEPSEEK_SYSTEM_PROMPT},
                    {"role": "user", "content": user_text},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=600,
            )
            content = resp.choices[0].message.content or ""
            return json.loads(content)

    def classify(
        self,
        alignment: HandAlignment,
        topology: TopologyResult,
    ) -> tuple[dict[str, ClassifiedLineOut], list[list[list[float]]], str, np.ndarray]:
        """Classify topology segments into major palm lines.

        Returns (lines_dict, other_lines_original, backend_name, overlay_bgr).
        """
        overlay_bgr = render_candidate_overlay(alignment, topology)
        seg_by_id = {s.seg_id: s for s in topology.segments}

        if not topology.segments:
            empty = {
                k: ClassifiedLineOut(line_type=k, detected=False, reason="未提取到有效掌纹线段")
                for k in ("heart_line", "head_line", "life_line", "fate_line")
            }
            return empty, [], "empty", overlay_bgr

        raw_assignment: dict[str, Any]
        backend_name: str
        if self._client is not None:
            geom_payload = _build_geometry_payload(alignment, topology)
            try:
                raw_assignment = self._call_deepseek(overlay_bgr, geom_payload)
                backend_name = f"deepseek:{self.model}"
            except Exception as exc:
                raw_assignment = classify_lines_heuristic(alignment, topology)
                backend_name = f"heuristic_fallback ({type(exc).__name__})"
        else:
            raw_assignment = classify_lines_heuristic(alignment, topology)
            backend_name = "heuristic_offline"

        lines_out: dict[str, ClassifiedLineOut] = {}
        assigned_ids: set[int] = set()

        for line_key in ("heart_line", "head_line", "life_line", "fate_line"):
            entry = raw_assignment.get(line_key, {})
            if not isinstance(entry, dict):
                entry = {}
            raw_ids = entry.get("segment_ids", [])
            valid_ids = []
            for x in raw_ids:
                try:
                    ix = int(x)
                except (TypeError, ValueError):
                    continue
                if ix in seg_by_id and ix not in valid_ids:
                    valid_ids.append(ix)

            conf = float(entry.get("confidence", 0.85))
            conf = max(0.0, min(1.0, conf))
            # Filter out low-confidence optional fate_line guesses (e.g. parallel diagonal creases)
            if line_key == "fate_line" and conf < 0.65:
                valid_ids = []

            if valid_ids:
                assigned_ids.update(valid_ids)
                pts_roi, _ = stitch_segments_ordered(valid_ids, seg_by_id, line_key)
                pts_orig = apply_affine_points(pts_roi, alignment.inv_affine_matrix)
                lines_out[line_key] = ClassifiedLineOut(
                    line_type=line_key,  # type: ignore[arg-type]
                    detected=True,
                    confidence=round(conf, 3),
                    reason=str(entry.get("reason", "")),
                    segment_ids=valid_ids,
                    points_roi=_simplify_polyline(pts_roi, epsilon=1.5),
                    points_original=_simplify_polyline(pts_orig, epsilon=2.0),
                )
            else:
                lines_out[line_key] = ClassifiedLineOut(
                    line_type=line_key,  # type: ignore[arg-type]
                    detected=False,
                    confidence=0.0,
                    reason=str(entry.get("reason", "未检测到该主线")),
                )

        # Remaining segments mapped back to original coordinates as auxiliary lines
        other_lines_orig: list[list[list[float]]] = []
        for seg in topology.segments:
            if seg.seg_id not in assigned_ids:
                pts_orig = apply_affine_points(seg.points, alignment.inv_affine_matrix)
                other_lines_orig.append(_simplify_polyline(pts_orig, epsilon=2.0))

        return lines_out, other_lines_orig, backend_name, overlay_bgr
