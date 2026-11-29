"""Stage 5: Canon-Vector + Eloquent Predictive Palmistry Interpreter.

Design principles (aligned with user feedback):
- Powered by the 135-card Eastern & Western palmistry canon retrieved via Feature Vector Mapping.
- Prose style: eloquent and cultured (文雅有书卷气) yet immediately clear to everyday readers (通俗易懂).
- NO book-title clutter in the body prose! Keep 90%+ of the body focused on deep, sharp, concrete
  analysis, blind spots, and age-anchored predictions; classical quotes/sources live separately in
  `matched_canons` for optional inspection.
- Strictly forbids vague Barnum-effect filler ("既理性又感性", "顺境逆境皆有收获", etc.).
- Produces rich deterministic synthesis offline and enhances it via DeepSeek JSON mode when enabled.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from openai import OpenAI

from palm_core.config.settings import get_settings
from palm_core.interpreter.retriever import CanonVectorRetriever, RetrievedCanon
from palm_core.pipeline.types import (
    BlindSpotItem,
    ClassifiedLineOut,
    HandShapeFeatures,
    InterpretationDimension,
    InterpretationReport,
    PalmGlobalFeatures,
    TimelinePrediction,
    UserProfile,
)

INTERPRETER_SYSTEM_PROMPT = """你是一位学养深厚、洞察人心的现代手相文化解读者。
你会收到计算机视觉系统实测出的【掌纹几何与九宫七丘数据】、【传统流年刻度事件】、【用户选填的年龄与性别】，以及系统通过特征向量映射从 135 条东西方手相典籍中召回的【高匹配断语素材】。

请基于这些真实测得的数据与召回素材，撰写一份**文雅清透、分析饱满、敢下明确判断、包含具体流年预测**的深度解读报告。

【文风与内容铁律（务必逐条严格遵守）】：
1. **文雅而易懂**：行文带一丝东方雅致韵味与分寸感（如“先守后破”“情理分明”“明堂收束”“厚积薄发”），但绝不用晦涩生僻的文言堆砌，确保普通读者一眼读懂、拍案称准。
2. **正文严禁堆砌典籍书名**：不要在正文里反复写“《神相全编》云……Cheiro说……《柳庄相法》言……”（典籍出处系统已单独放在底部溯源区）。请把全部篇幅倾注在**扎实的个人特质剖析、现实行为画像、具体短板与趋势预测**上！
3. **彻底杜绝笼统废话（反巴纳姆效应）**：
   - 严禁出现“既理性又感性”“既稳重又灵活”“既有挑战也有机遇”“保持积极心态就能顺利”这类两头讨好、放谁身上都成立的套话；
   - 每一段必须下**鲜明倾向判断**（例如：偏向先控风险还是先搏机会？亲密中易卡在疏离冷处理还是控制欲过强？赚钱靠专业复利还是跨界溢价？）。
4. **必须包含具体、落地的预测（流年推演）**：
   - 结合 `user_profile.age`（若用户提供）与 `timeline_events`（人地脱合岁数、35岁中指/人纹交点、50岁天纹交点、分叉/拐点岁数），给出 3–4 个明确年龄区间的趋势推演；
   - 若用户填了年龄（如 26 岁），必须明确区分：`past_echo`（早年印证）、`current_window`（当下 ±2 岁正在经历的课题）、`near_term`（未来 1–3 年具体动向预测）、`mid_long_term`（35/40+ 岁中长期格局）；
   - 严守合规底线：不做具体疾病诊断、死亡/寿命断言或极端恐吓，仅聚焦事业选择、财帛节奏、情感模式、关键转折窗口与精力节律推演。
5. **严禁编造未检出纹线**：若某条线 `detected=false`（例如无明显事业线），须如实按“无定柱、自由多轨”或“局部较浅”剖析，绝不虚构。

【严格返回合法 JSON，结构如下】：
{
  "headline": "12-20字雅致而精准的总断标题（如：方掌深合，先守后破之象）",
  "archetype_tag": "6-10字格局短签（如：土掌长合・后程破局格）",
  "overall_summary": "220-300字深度总论：紧扣手型、左右手先天/后天基调、三纹格局与明堂宽窄，直接点明核心底色、性格反差与一生发力节奏（不提书名）",
  "strengths": [
    "优势1（35-55字，具体到工作/处事/情感中的实际表现）",
    "优势2（35-55字）",
    "优势3（35-55字）"
  ],
  "blind_spots": [
    {"title": "4-8字痛点标题", "issue": "45-70字直指性格盲区或容易踩的现实坑", "advice": "35-55字具体可落地的趋避做法"},
    {"title": "...", "issue": "...", "advice": "..."},
    {"title": "...", "issue": "...", "advice": "..."}
  ],
  "timeline_predictions": [
    {
      "stage_label": "阶段名（如：早年印证 / 当下关口 / 近三年走势 / 中盘定鼎）",
      "age_range": "具体岁数段（如：26–29岁）",
      "relation_to_now": "past_echo | current_window | near_term | mid_long_term",
      "theme": "6-12字阶段主题",
      "prediction": "80-120字具体预测：明确指出此窗口在事业、财务、关系或生活重心上最可能发生的变动、机遇与隐患",
      "advice": "35-55字该阶段的实操建议",
      "anchor_basis": "对应的掌纹几何依据（如：人地合纹脱合段 / 智慧线中指35岁刻度）"
    }
  ],
  "dimensions": {
    "emotion": "150-210字情感与亲密关系深度分析（择偶偏好、相处模式、未来1-3年情感动向与磨合痛点）",
    "mind": "150-210字思维方式与决策格局深度分析（认知盲点、决策快慢、最适合的发力方式）",
    "career": "150-210字事业脉络与财帛格局深度分析（适合赛道、赚钱方式、漏财风险与升维路径）",
    "vitality": "130-180字精力节律与内在修为分析（能量续航特点、易耗损诱因、中后程节律建议）"
  },
  "special_notes": ["1-3条精炼特别提示（如先天/后天手对照提示、共起点/川字/明堂特别格局提示）"]
}"""


def _build_evidence(line: ClassifiedLineOut) -> list[str]:
    f = line.features
    if not f:
        return []
    ev = [
        f"相对长度 {f.norm_length:.2f}",
        f"弯曲比 {f.curvature:.2f} · 清晰度 {int(f.clarity * 100)}%",
        f"落宫：{f.end_mount}",
    ]
    if f.clarity_trend == "rising":
        ev.append("走势：前浅后深（后程渐旺）")
    elif f.clarity_trend == "fading":
        ev.append("走势：前深后浅（中后宜蓄力）")
    if f.forks > 0:
        ev.append(f"分支交汇 {f.forks} 处")
    if f.breaks > 0:
        ev.append(f"细微转折/断续 {f.breaks} 处")
    return ev


def _score_line(line: ClassifiedLineOut) -> int:
    if not line.detected or not line.features:
        return 64
    f = line.features
    base = 72.0 + min(f.norm_length, 1.25) * 11.0 + f.clarity * 12.0 - f.breaks * 3.0
    return int(max(58, min(96, round(base))))


def _relation_for_age(age_mid: int, user_age: int | None) -> str:
    if user_age is None:
        if age_mid <= 28:
            return "near_term"
        return "mid_long_term"
    if age_mid < user_age - 3:
        return "past_echo"
    if abs(age_mid - user_age) <= 3:
        return "current_window"
    if age_mid <= user_age + 6:
        return "near_term"
    return "mid_long_term"


class PalmistryInterpreter:
    """Canon Feature-Vector Retriever + DeepSeek Eloquent Predictive Interpreter."""

    def __init__(
        self,
        canon_dir: Path | None = None,
        enable_deepseek: bool | None = None,
    ) -> None:
        self.retriever = CanonVectorRetriever(canon_dir=canon_dir)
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

    def _build_deterministic_report(
        self,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
        global_features: PalmGlobalFeatures,
        user_profile: UserProfile,
        retrieved: list[RetrievedCanon],
    ) -> InterpretationReport:
        by_cat: dict[str, list[RetrievedCanon]] = {}
        for r in retrieved:
            by_cat.setdefault(r.card.category, []).append(r)

        def _join_text(cats: tuple[str, ...], attr: str, limit: int = 2) -> str:
            pieces = []
            for c in cats:
                for item in by_cat.get(c, []):
                    val = getattr(item.card, attr, "")
                    if val and val not in pieces:
                        pieces.append(val)
                    if len(pieces) >= limit:
                        break
                if len(pieces) >= limit:
                    break
            return " ".join(pieces)

        heart = lines.get("heart_line")
        head = lines.get("head_line")
        life = lines.get("life_line")
        fate = lines.get("fate_line")

        shape_short = hand_shape.hand_element.split("（")[0]
        rel_labels = {
            "long_join": "人地长合・后程破局格",
            "moderate_join": "人地相合・谋定稳行格",
            "slight_join": "人地微接・早慧自立格",
            "separated": "三纹并立・川字破界格",
            "wide_separated": "人地阔离・锐意开拓格",
            "simian": "天人通贯・专志刚决格",
        }
        archetype = f"{shape_short}・{rel_labels.get(global_features.head_life_relation, '三纹清朗格').split('・')[-1]}"
        headline = f"{shape_short}立基，{rel_labels.get(global_features.head_life_relation, '纹路清朗')}之象"

        overall_parts = [
            global_features.hand_role_note,
            _join_text(("hand_shape", "pattern"), "verdict", limit=2),
            _join_text(("head_line", "life_line"), "prediction", limit=1),
        ]
        overall_summary = " ".join(p for p in overall_parts if p).strip()

        strengths = [
            item.card.verdict
            for item in retrieved[:3]
            if item.card.verdict
        ]
        blind_spots = [
            BlindSpotItem(
                title=item.card.title.split("・")[-1][:10],
                issue=item.card.blind_spot,
                advice=item.card.prediction,
            )
            for item in retrieved[:3]
        ]

        # Build timeline predictions from localized CV events + timing canon cards
        timeline_preds: list[TimelinePrediction] = []
        timing_cards = by_cat.get("timing", []) + by_cat.get("pattern", [])
        used_ages: set[int] = set()

        for ev in global_features.timeline_events[:3]:
            rel = _relation_for_age(ev.age_mid, user_profile.age)
            stage_map = {
                "past_echo": "早年印证",
                "current_window": "当下关口",
                "near_term": "近期关键窗",
                "mid_long_term": "中长期转折",
            }
            card = timing_cards[len(timeline_preds) % len(timing_cards)].card if timing_cards else None
            timeline_preds.append(
                TimelinePrediction(
                    stage_label=stage_map.get(rel, "流年节点"),
                    age_range=ev.age_range,
                    relation_to_now=rel,
                    theme=card.title.split("・")[-1] if card else "阶段重心转换",
                    prediction=card.prediction if card else ev.note,
                    advice=card.blind_spot if card else "把握节奏切换，提前做好能力与资源预备。",
                    anchor_basis=f"{ev.mount_zone} · {ev.note}",
                )
            )
            used_ages.add(ev.age_mid)

        # Ensure at least 3 chronological anchors (near-term, ~35 axis, ~45-50 harvest)
        base_anchors = [
            (user_profile.age + 2 if user_profile.age else 27, "近期走势", "26–29岁" if not user_profile.age else f"{user_profile.age}–{user_profile.age+3}岁", "主线当下段落与人地起势"),
            (35, "中盘定鼎", "33–37岁", "智慧线中指35岁基准刻度"),
            (48, "中晚厚积", "45–52岁", "生命线中下段与天纹50岁基准"),
        ]
        for age_m, label, arange, basis in base_anchors:
            if len(timeline_preds) >= 3:
                break
            if any(abs(age_m - u) <= 3 for u in used_ages):
                continue
            card = timing_cards[len(timeline_preds) % len(timing_cards)].card if timing_cards else None
            timeline_preds.append(
                TimelinePrediction(
                    stage_label=label,
                    age_range=arange,
                    relation_to_now=_relation_for_age(age_m, user_profile.age),
                    theme=card.title.split("・")[-1] if card else label,
                    prediction=card.prediction if card else "阶段重心趋向聚焦与复利兑现，宜深耕核心壁垒。",
                    advice=card.blind_spot if card else "守稳现金流与精力节奏，不盲目分散战线。",
                    anchor_basis=basis,
                )
            )
            used_ages.add(age_m)

        # 4 core dimensions
        mingtang_label = {"narrow": "偏紧收束", "balanced": "端正适中", "wide": "宽阔舒展"}.get(
            global_features.mingtang_state, "适中"
        )
        dimensions = [
            InterpretationDimension(
                key="emotion",
                title="情感与亲密关系",
                line_ref="heart_line",
                summary=by_cat["heart_line"][0].card.title if by_cat.get("heart_line") else "情感走势",
                detail=(
                    _join_text(("heart_line",), "verdict", 2) + " " + _join_text(("heart_line",), "prediction", 1)
                    if heart and heart.detected
                    else "当前画面感情线较浅，建议光线均匀后重拍。"
                ).strip(),
                evidence=_build_evidence(heart) if heart and heart.detected else [],
                score=_score_line(heart) if heart else 64,
            ),
            InterpretationDimension(
                key="mind",
                title="思维方式与决策格局",
                line_ref="head_line",
                summary=by_cat["head_line"][0].card.title if by_cat.get("head_line") else "思维格局",
                detail=(
                    _join_text(("head_line",), "verdict", 2) + " " + _join_text(("head_line",), "prediction", 1)
                    if head and head.detected
                    else "当前画面智慧线对比度偏低，建议微调光照复测。"
                ).strip(),
                evidence=(
                    _build_evidence(head)
                    + (
                        [f"人地共起点占比 {head.features.head_life_joined_ratio:.2f}"]
                        if head and head.features and head.features.head_life_joined_ratio is not None
                        else []
                    )
                ),
                score=_score_line(head) if head else 64,
            ),
            InterpretationDimension(
                key="career",
                title="事业脉络与财帛格局",
                line_ref="fate_line" if (fate and fate.detected) else None,
                summary=by_cat["fate_line"][0].card.title if by_cat.get("fate_line") else shape_short,
                detail=(
                    _join_text(("fate_line", "pattern", "hand_shape"), "verdict", 2)
                    + " "
                    + _join_text(("fate_line", "pattern"), "prediction", 1)
                ).strip(),
                evidence=(
                    (_build_evidence(fate) if fate and fate.detected else ["无显著独立玉柱纹（自由多轨格）"])
                    + [
                        f"明堂天人间距：{mingtang_label}",
                        f"掌长宽比 {hand_shape.palm_aspect_ratio:.2f} · 指掌比 {hand_shape.finger_to_palm_ratio:.2f}",
                    ]
                ),
                score=_score_line(fate) if (fate and fate.detected) else 78,
            ),
            InterpretationDimension(
                key="vitality",
                title="精力节律与内在修为",
                line_ref="life_line",
                summary=by_cat["life_line"][0].card.title if by_cat.get("life_line") else "精力底盘",
                detail=(
                    _join_text(("life_line",), "verdict", 2) + " " + _join_text(("life_line",), "prediction", 1)
                    if life and life.detected
                    else "当前画面生命线偏浅，建议自然摊掌复测。"
                ).strip(),
                evidence=_build_evidence(life) if life and life.detected else [],
                score=_score_line(life) if life else 64,
            ),
        ]

        special_notes = [global_features.hand_role_note]
        if global_features.is_simian_line:
            special_notes.append("检测到通贯掌（断掌）特征：情理合流、专注度极高，需留出柔和缓冲。")
        elif global_features.is_chuan_palm:
            special_notes.append("检测到川字掌起势：独立自主与执行魄力突出，利外拓破局。")
        elif global_features.head_life_relation == "long_join":
            special_notes.append("人地合纹偏长：早年风控审慎，脱合窗口期后自主爆发力显著增强。")

        return InterpretationReport(
            headline=headline,
            archetype_tag=archetype,
            overall_summary=overall_summary,
            strengths=strengths,
            blind_spots=blind_spots,
            timeline_predictions=timeline_preds,
            dimensions=dimensions,
            special_notes=special_notes,
            matched_canons=CanonVectorRetriever.to_public_cards(retrieved),
            generated_by="canon_vector_engine",
        )

    def _synthesize_with_deepseek(
        self,
        base_report: InterpretationReport,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
        global_features: PalmGlobalFeatures,
        user_profile: UserProfile,
        retrieved: list[RetrievedCanon],
    ) -> InterpretationReport:
        assert self._client is not None
        payload = {
            "user_profile": {
                "age": user_profile.age,
                "gender": user_profile.gender,
                "handedness": hand_shape.handedness,
                "hand_role_note": global_features.hand_role_note,
            },
            "hand_shape": hand_shape.model_dump(),
            "global_features": global_features.model_dump(),
            "measured_lines": {
                k: {
                    "detected": v.detected,
                    "confidence": v.confidence,
                    "features": v.features.model_dump() if v.features else None,
                }
                for k, v in lines.items()
            },
            "retrieved_canon_materials": [
                {
                    "title": r.card.title,
                    "similarity": r.similarity,
                    "verdict": r.card.verdict,
                    "prediction": r.card.prediction,
                    "blind_spot": r.card.blind_spot,
                }
                for r in retrieved
            ],
        }

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": INTERPRETER_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            temperature=0.55,
            max_tokens=2200,
        )
        data = json.loads(resp.choices[0].message.content or "{}")

        if isinstance(data.get("headline"), str) and data["headline"].strip():
            base_report.headline = data["headline"].strip()
        if isinstance(data.get("archetype_tag"), str) and data["archetype_tag"].strip():
            base_report.archetype_tag = data["archetype_tag"].strip()
        if isinstance(data.get("overall_summary"), str) and data["overall_summary"].strip():
            base_report.overall_summary = data["overall_summary"].strip()

        if isinstance(data.get("strengths"), list):
            clean_s = [str(x).strip() for x in data["strengths"] if str(x).strip()]
            if clean_s:
                base_report.strengths = clean_s[:4]

        if isinstance(data.get("blind_spots"), list):
            parsed_bs = []
            for item in data["blind_spots"]:
                if isinstance(item, dict) and item.get("title") and item.get("issue"):
                    parsed_bs.append(
                        BlindSpotItem(
                            title=str(item["title"]).strip(),
                            issue=str(item["issue"]).strip(),
                            advice=str(item.get("advice", "")).strip(),
                        )
                    )
            if parsed_bs:
                base_report.blind_spots = parsed_bs[:4]

        if isinstance(data.get("timeline_predictions"), list):
            parsed_tp = []
            for item in data["timeline_predictions"]:
                if isinstance(item, dict) and item.get("age_range") and item.get("prediction"):
                    rel = str(item.get("relation_to_now", "near_term")).strip()
                    if rel not in ("past_echo", "current_window", "near_term", "mid_long_term"):
                        rel = "near_term"
                    parsed_tp.append(
                        TimelinePrediction(
                            stage_label=str(item.get("stage_label", "流年节点")).strip(),
                            age_range=str(item["age_range"]).strip(),
                            relation_to_now=rel,
                            theme=str(item.get("theme", "")).strip(),
                            prediction=str(item["prediction"]).strip(),
                            advice=str(item.get("advice", "")).strip(),
                            anchor_basis=str(item.get("anchor_basis", "")).strip(),
                        )
                    )
            if parsed_tp:
                base_report.timeline_predictions = parsed_tp[:4]

        dims_map = data.get("dimensions", {})
        if isinstance(dims_map, dict):
            for dim in base_report.dimensions:
                val = dims_map.get(dim.key)
                if isinstance(val, str) and val.strip():
                    dim.detail = val.strip()

        if isinstance(data.get("special_notes"), list):
            notes = [str(x).strip() for x in data["special_notes"] if str(x).strip()]
            if notes:
                base_report.special_notes = notes[:3]

        base_report.generated_by = f"canon_vector+deepseek:{self.model}"
        return base_report

    def interpret(
        self,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
        global_features: PalmGlobalFeatures | None = None,
        user_profile: UserProfile | None = None,
    ) -> InterpretationReport:
        gf = global_features or PalmGlobalFeatures()
        profile = user_profile or UserProfile()
        retrieved = self.retriever.retrieve(
            lines=lines,
            hand_shape=hand_shape,
            global_features=gf,
            user_profile=profile,
            top_k=12,
        )
        report = self._build_deterministic_report(lines, hand_shape, gf, profile, retrieved)
        if self._client is not None:
            try:
                report = self._synthesize_with_deepseek(
                    report, lines, hand_shape, gf, profile, retrieved
                )
            except Exception:
                # Gracefully retain canon vector deterministic report
                pass
        return report
