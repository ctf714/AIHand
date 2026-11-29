"""Stage 5: Dual-layer palmistry interpreter (YAML deterministic rule engine + optional DeepSeek polish).

Design principle:
- Every interpretation statement MUST be grounded in actual extracted geometric features.
- Layer 1 (YAML rule engine) always runs offline and produces a complete structured report + evidence.
- Layer 2 (optional DeepSeek refinement) polishes prose into a cohesive Chinese reading while
  strictly preserving all factual measurements and never fabricating missing lines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from palm_core.config.settings import PROJECT_ROOT, get_settings
from palm_core.pipeline.types import (
    ClassifiedLineOut,
    HandShapeFeatures,
    InterpretationDimension,
    InterpretationReport,
)

DEFAULT_RULES_PATH = (
    PROJECT_ROOT / "packages" / "palm_core" / "config" / "rules" / "palmistry_rules.yaml"
)

INTERPRETER_SYSTEM_PROMPT = """你是一位文风温润、客观专业、富有洞察力的手相文化解读者。
你会收到计算机视觉系统提取的真实手型参数、掌纹量化特征以及规则引擎初稿。
请基于这些**真实已测得的几何数据**润色输出一份连贯、有温度、不浮夸的中文解读报告。
【硬性约束】：
1. 严禁捏造输入中未检测到的纹线或特征（若某条线 detected=false，必须如实说明未清晰检测到）。
2. 严禁做出宿命论、医疗诊断、疾病预测、寿命断言或投资建议；保持积极建设性的趣味文化解读口吻。
3. 严格返回合法 JSON，结构如下：
{
  "headline": "一句12-20字的精炼整体气质标题",
  "overall_summary": "120-180字综合总评，将手型与已检测主线有机串联",
  "dimension_details": {
    "emotion": "80-120字情感维度润色解读",
    "mind": "80-120字思维维度润色解读",
    "vitality": "80-120字精力节奏维度润色解读",
    "career": "60-100字事业与手型综合解读"
  }
}"""


def _build_evidence(line: ClassifiedLineOut) -> list[str]:
    f = line.features
    if not f:
        return []
    ev = [
        f"相对长度 {f.norm_length:.2f}（按掌宽归一化）",
        f"弯曲比 {f.curvature:.2f}，清晰度 {int(f.clarity * 100)}%",
    ]
    zone_map = {
        "under_index": "止于食指下方",
        "between_index_middle": "落于食指与中指之间",
        "under_middle": "止于中指下方",
        "under_ring_or_short": "末端偏右/偏精炼",
        "horizontal_rational": "走向平直横贯",
        "gentle_balanced_slope": "微斜舒展",
        "deep_moon_mount_slope": "向掌右下显著下倾",
        "deep_wide_arc": "大弧度延伸至腕部",
        "deep_narrow_arc": "稳步紧贴大鱼际延伸",
        "moderate_reach": "延伸至下掌中部",
        "reaches_middle_finger": "上行直指中指区",
        "stops_near_heart": "延伸至感情线附近",
        "lower_palm_segment": "见于下掌区域",
    }
    if f.end_zone in zone_map:
        ev.append(f"走向分区：{zone_map[f.end_zone]}")
    if f.breaks > 0:
        ev.append(f"检测到 {f.breaks} 处细微断续/转折")
    if f.forks > 0:
        ev.append(f"检测到 {f.forks} 处分支交汇")
    return ev


def _score_line(line: ClassifiedLineOut) -> int:
    if not line.detected or not line.features:
        return 60
    f = line.features
    base = 72.0 + min(f.norm_length, 1.2) * 12.0 + f.clarity * 12.0 - f.breaks * 3.0
    return int(max(55, min(96, round(base))))


class PalmistryInterpreter:
    """Rule-based + optional DeepSeek-polished interpretation engine."""

    def __init__(
        self,
        rules_path: Path | None = None,
        enable_deepseek: bool | None = None,
    ) -> None:
        self.rules_path = rules_path or DEFAULT_RULES_PATH
        self.rules: dict[str, Any] = yaml.safe_load(self.rules_path.read_text(encoding="utf-8"))

        settings = get_settings()
        self.enable_deepseek = (
            settings.enable_deepseek_interpreter if enable_deepseek is None else enable_deepseek
        )
        self.model = settings.deepseek_model
        self._client: OpenAI | None = None
        if self.enable_deepseek and settings.deepseek_api_key:
            self._client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                timeout=settings.deepseek_timeout,
            )

    def _evaluate_rules(
        self,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
    ) -> InterpretationReport:
        dims_cfg = self.rules["dimensions"]
        q_mod = self.rules["quality_modifiers"]
        dimensions: list[InterpretationDimension] = []
        special_notes: list[str] = []

        # 1. Heart Line -> emotion
        heart = lines.get("heart_line")
        if heart and heart.detected and heart.features:
            f = heart.features
            rc = dims_cfg["heart_line"]["rules"]
            parts = []
            if f.norm_length >= rc["length"]["long_threshold"]:
                parts.append(rc["length"]["long_text"])
            elif f.norm_length <= rc["length"]["short_threshold"]:
                parts.append(rc["length"]["short_text"])
            else:
                parts.append(rc["length"]["medium_text"])

            parts.append(
                rc["curvature"]["curved_text"]
                if f.curvature >= rc["curvature"]["curved_threshold"]
                else rc["curvature"]["straight_text"]
            )
            if f.end_zone in rc["end_zones"]:
                parts.append(rc["end_zones"][f.end_zone])
            if f.clarity >= 0.72:
                parts.append(q_mod["high_clarity"])
            elif f.clarity < 0.50:
                parts.append(q_mod["low_clarity"])
            if f.forks > 0:
                parts.append(q_mod["has_forks"])
            if f.breaks > 0:
                parts.append(q_mod["has_breaks"])

            dimensions.append(
                InterpretationDimension(
                    key="emotion",
                    title=dims_cfg["heart_line"]["title"],
                    line_ref="heart_line",
                    summary=parts[0],
                    detail=" ".join(parts),
                    evidence=_build_evidence(heart),
                    score=_score_line(heart),
                )
            )
        else:
            dimensions.append(
                InterpretationDimension(
                    key="emotion",
                    title=dims_cfg["heart_line"]["title"],
                    line_ref="heart_line",
                    summary="未清晰检测到完整感情线",
                    detail=dims_cfg["heart_line"]["missing_summary"],
                    evidence=[],
                    score=60,
                )
            )

        # 2. Head Line -> mind
        head = lines.get("head_line")
        if head and head.detected and head.features:
            f = head.features
            rc = dims_cfg["head_line"]["rules"]
            parts = []
            if f.norm_length >= rc["length"]["long_threshold"]:
                parts.append(rc["length"]["long_text"])
            elif f.norm_length <= rc["length"]["short_threshold"]:
                parts.append(rc["length"]["short_text"])
            else:
                parts.append(rc["length"]["medium_text"])

            if f.end_zone in rc["end_zones"]:
                parts.append(rc["end_zones"][f.end_zone])

            if f.head_life_joined_ratio is not None:
                if f.head_life_joined_ratio > 0.02:
                    parts.append(rc["joined_start"]["joined_text"])
                    special_notes.append("智慧线与生命线在虎口处共起点：思考周密、行事稳健。")
                else:
                    parts.append(rc["joined_start"]["separate_text"])
                    special_notes.append("智慧线与生命线起点分离：独立决断力突出、敢于创新尝试。")

            if f.forks > 0:
                parts.append(q_mod["has_forks"])

            dimensions.append(
                InterpretationDimension(
                    key="mind",
                    title=dims_cfg["head_line"]["title"],
                    line_ref="head_line",
                    summary=parts[0],
                    detail=" ".join(parts),
                    evidence=_build_evidence(head),
                    score=_score_line(head),
                )
            )
        else:
            dimensions.append(
                InterpretationDimension(
                    key="mind",
                    title=dims_cfg["head_line"]["title"],
                    line_ref="head_line",
                    summary="未清晰检测到完整智慧线",
                    detail=dims_cfg["head_line"]["missing_summary"],
                    evidence=[],
                    score=60,
                )
            )

        # 3. Life Line -> vitality
        life = lines.get("life_line")
        if life and life.detected and life.features:
            f = life.features
            rc = dims_cfg["life_line"]["rules"]
            parts = []
            if f.norm_length >= rc["length"]["long_threshold"]:
                parts.append(rc["length"]["long_text"])
            elif f.norm_length <= rc["length"]["short_threshold"]:
                parts.append(rc["length"]["short_text"])
            else:
                parts.append(rc["length"]["medium_text"])
            if f.end_zone in rc["end_zones"]:
                parts.append(rc["end_zones"][f.end_zone])
            if f.breaks > 0:
                parts.append(q_mod["has_breaks"])

            dimensions.append(
                InterpretationDimension(
                    key="vitality",
                    title=dims_cfg["life_line"]["title"],
                    line_ref="life_line",
                    summary=parts[0],
                    detail=" ".join(parts),
                    evidence=_build_evidence(life),
                    score=_score_line(life),
                )
            )
        else:
            dimensions.append(
                InterpretationDimension(
                    key="vitality",
                    title=dims_cfg["life_line"]["title"],
                    line_ref="life_line",
                    summary="未清晰检测到完整生命线",
                    detail=dims_cfg["life_line"]["missing_summary"],
                    evidence=[],
                    score=60,
                )
            )

        # 4. Fate Line + Hand Shape -> career
        fate = lines.get("fate_line")
        fate_cfg = dims_cfg["fate_line"]
        if fate and fate.detected and fate.features:
            career_detail = (
                f"结合您的{hand_shape.hand_element}，{fate_cfg['present_text']}"
            )
            career_ev = _build_evidence(fate) + [
                f"掌长宽比 {hand_shape.palm_aspect_ratio:.2f}，指掌比 {hand_shape.finger_to_palm_ratio:.2f}"
            ]
            career_score = _score_line(fate)
        else:
            career_detail = (
                f"结合您的{hand_shape.hand_element}，{fate_cfg['absent_text']}"
            )
            career_ev = [
                f"手型归类：{hand_shape.hand_element}",
                f"掌长宽比 {hand_shape.palm_aspect_ratio:.2f}，指掌比 {hand_shape.finger_to_palm_ratio:.2f}",
            ]
            career_score = 76

        dimensions.append(
            InterpretationDimension(
                key="career",
                title=fate_cfg["title"],
                line_ref="fate_line" if (fate and fate.detected) else None,
                summary=hand_shape.hand_element,
                detail=career_detail,
                evidence=career_ev,
                score=career_score,
            )
        )

        # Check Simian line (shared segments between heart and head)
        if heart and head and heart.detected and head.detected:
            if set(heart.segment_ids) == set(head.segment_ids) and heart.segment_ids:
                special_notes.append("检测到通贯掌（断掌）特征：感情线与智慧线合流，专注力与执行意志高度集中。")

        detected_count = sum(1 for k in ("heart_line", "head_line", "life_line") if lines.get(k) and lines[k].detected)
        headline = f"{hand_shape.hand_element.split('（')[0]}・三大主线识别 {detected_count}/3"
        overall_summary = (
            f"本次识别为{hand_shape.handedness}手（{hand_shape.hand_element}）。"
            + " ".join(d.summary for d in dimensions[:3] if d.evidence)
        )

        return InterpretationReport(
            headline=headline,
            overall_summary=overall_summary,
            dimensions=dimensions,
            special_notes=special_notes,
            generated_by="rule_engine",
        )

    def _polish_with_deepseek(
        self,
        base_report: InterpretationReport,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
    ) -> InterpretationReport:
        assert self._client is not None
        payload = {
            "hand_shape": hand_shape.model_dump(),
            "lines": {
                k: {
                    "detected": v.detected,
                    "confidence": v.confidence,
                    "features": v.features.model_dump() if v.features else None,
                }
                for k, v in lines.items()
            },
            "rule_draft": {
                "dimensions": [
                    {"key": d.key, "title": d.title, "detail": d.detail, "evidence": d.evidence}
                    for d in base_report.dimensions
                ],
                "special_notes": base_report.special_notes,
            },
        }

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": INTERPRETER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            temperature=0.45,
            max_tokens=900,
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        if data.get("headline"):
            base_report.headline = str(data["headline"])
        if data.get("overall_summary"):
            base_report.overall_summary = str(data["overall_summary"])
        dim_details = data.get("dimension_details", {})
        if isinstance(dim_details, dict):
            for dim in base_report.dimensions:
                if dim.key in dim_details and isinstance(dim_details[dim.key], str) and dim_details[dim.key].strip():
                    dim.detail = dim_details[dim.key].strip()
        base_report.generated_by = f"rule_engine+deepseek:{self.model}"
        return base_report

    def interpret(
        self,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
    ) -> InterpretationReport:
        report = self._evaluate_rules(lines, hand_shape)
        if self._client is not None:
            try:
                report = self._polish_with_deepseek(report, lines, hand_shape)
            except Exception:
                # Gracefully preserve deterministic YAML rule engine report
                pass
        return report
