"""Feature-Vector Mapping & Symbolic Guard Retriever over the 135-card palmistry canon base.

Architecture:
1. Loads all YAML canon files from `packages/palm_core/config/canon/*.yaml`.
2. Encodes extracted palm measurements into a normalized continuous feature vector.
3. Filters cards by exact symbolic `requires` guards (preventing false pattern hits like Simian/Chuan).
4. Scores surviving cards via Gaussian-RBF + Cosine feature-subspace similarity plus specificity boost.
5. Returns diverse, category-balanced Top-K matched canon cards for downstream interpretation & UI tracing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from palm_core.config.settings import PROJECT_ROOT
from palm_core.pipeline.types import (
    ClassifiedLineOut,
    HandShapeFeatures,
    MatchedCanonCard,
    PalmGlobalFeatures,
    UserProfile,
)

DEFAULT_CANON_DIR = PROJECT_ROOT / "packages" / "palm_core" / "config" / "canon"

# Normalization bounds (min, max) for each continuous feature dimension
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "heart_len": (0.40, 1.25),
    "heart_curve": (1.00, 1.25),
    "heart_clarity": (0.35, 1.00),
    "heart_end_x": (0.22, 0.72),
    "heart_angle_abs": (0.0, 40.0),
    "heart_forks": (0.0, 3.0),
    "heart_breaks": (0.0, 2.0),
    "head_len": (0.45, 1.35),
    "head_curve": (1.00, 1.25),
    "head_clarity": (0.35, 1.00),
    "head_slope": (5.0, 55.0),
    "head_life_join": (0.0, 0.40),
    "head_forks": (0.0, 3.0),
    "head_breaks": (0.0, 2.0),
    "life_len": (0.55, 1.60),
    "life_curve": (1.00, 1.32),
    "life_clarity": (0.35, 1.00),
    "life_forks": (0.0, 3.0),
    "life_breaks": (0.0, 2.0),
    "fate_detected": (0.0, 1.0),
    "fate_len": (0.30, 1.20),
    "fate_clarity": (0.35, 1.00),
    "fate_start_x": (0.30, 0.75),
    "tian_ren_gap": (0.06, 0.30),
    "palm_aspect": (1.35, 1.78),
    "finger_ratio": (0.76, 1.05),
    "is_simian": (0.0, 1.0),
    "is_chuan": (0.0, 1.0),
    "aux_count": (0.0, 5.0),
    "total_breaks": (0.0, 3.0),
}


@dataclass
class CanonCard:
    id: str
    category: str
    title: str
    source: str
    quote: str
    requires: dict[str, Any]
    prototype: dict[str, float]
    verdict: str
    prediction: str
    blind_spot: str


@dataclass
class RetrievedCanon:
    card: CanonCard
    similarity: float
    matched_reason: str


def _norm_val(key: str, raw: float) -> float:
    lo, hi = FEATURE_BOUNDS.get(key, (0.0, 1.0))
    return float(np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def encode_user_features(
    lines: dict[str, ClassifiedLineOut],
    hand_shape: HandShapeFeatures,
    global_features: PalmGlobalFeatures,
) -> dict[str, float]:
    """Encode palm analysis results into a flat raw feature dict."""
    vec: dict[str, float] = {
        "palm_aspect": hand_shape.palm_aspect_ratio,
        "finger_ratio": hand_shape.finger_to_palm_ratio,
        "is_simian": 1.0 if global_features.is_simian_line else 0.0,
        "is_chuan": 1.0 if global_features.is_chuan_palm else 0.0,
        "aux_count": float(global_features.auxiliary_line_count),
    }
    if global_features.tian_ren_gap_ratio is not None:
        vec["tian_ren_gap"] = global_features.tian_ren_gap_ratio

    total_breaks = 0
    heart = lines.get("heart_line")
    if heart and heart.detected and heart.features:
        f = heart.features
        vec["heart_len"] = f.norm_length
        vec["heart_curve"] = f.curvature
        vec["heart_clarity"] = f.clarity
        vec["heart_end_x"] = f.end_point_norm[0]
        # Heart line runs right->left so angle is around +/-180 deg; measure deviation from horizontal
        dev = abs(abs(f.mean_angle_deg) - 180.0) if abs(f.mean_angle_deg) > 90 else abs(f.mean_angle_deg)
        vec["heart_angle_abs"] = dev
        vec["heart_forks"] = float(f.forks)
        vec["heart_breaks"] = float(f.breaks)
        total_breaks += f.breaks

    head = lines.get("head_line")
    if head and head.detected and head.features:
        f = head.features
        vec["head_len"] = f.norm_length
        vec["head_curve"] = f.curvature
        vec["head_clarity"] = f.clarity
        vec["head_slope"] = max(0.0, f.mean_angle_deg)
        vec["head_forks"] = float(f.forks)
        vec["head_breaks"] = float(f.breaks)
        if f.head_life_joined_ratio is not None:
            vec["head_life_join"] = f.head_life_joined_ratio
        total_breaks += f.breaks

    life = lines.get("life_line")
    if life and life.detected and life.features:
        f = life.features
        vec["life_len"] = f.norm_length
        vec["life_curve"] = f.curvature
        vec["life_clarity"] = f.clarity
        vec["life_forks"] = float(f.forks)
        vec["life_breaks"] = float(f.breaks)
        total_breaks += f.breaks

    fate = lines.get("fate_line")
    if fate and fate.detected and fate.features:
        f = fate.features
        vec["fate_detected"] = 1.0
        vec["fate_len"] = f.norm_length
        vec["fate_clarity"] = f.clarity
        vec["fate_start_x"] = f.start_point_norm[0]
        total_breaks += f.breaks
    else:
        vec["fate_detected"] = 0.0

    vec["total_breaks"] = float(total_breaks)
    return vec


def _satisfies_requires(
    req: dict[str, Any],
    lines: dict[str, ClassifiedLineOut],
    hand_shape: HandShapeFeatures,
    global_features: PalmGlobalFeatures,
    user_profile: UserProfile,
) -> bool:
    heart = lines.get("heart_line")
    head = lines.get("head_line")
    life = lines.get("life_line")
    fate = lines.get("fate_line")

    total_forks = sum(
        (ln.features.forks if ln and ln.detected and ln.features else 0)
        for ln in (heart, head, life, fate)
    )
    total_breaks = sum(
        (ln.features.breaks if ln and ln.detected and ln.features else 0)
        for ln in (heart, head, life, fate)
    )

    for k, expected in req.items():
        if k == "heart_detected":
            if bool(heart and heart.detected and heart.features) != bool(expected):
                return False
        elif k == "head_detected":
            if bool(head and head.detected and head.features) != bool(expected):
                return False
        elif k == "life_detected":
            if bool(life and life.detected and life.features) != bool(expected):
                return False
        elif k == "fate_detected":
            if bool(fate and fate.detected and fate.features) != bool(expected):
                return False
        elif k == "heart_end_zone":
            if not (heart and heart.features and heart.features.end_zone == expected):
                return False
        elif k == "head_end_zone":
            if not (head and head.features and head.features.end_zone == expected):
                return False
        elif k == "life_end_zone":
            if not (life and life.features and life.features.end_zone == expected):
                return False
        elif k == "fate_end_zone":
            if not (fate and fate.features and fate.features.end_zone == expected):
                return False
        elif k == "heart_clarity_trend":
            if not (heart and heart.features and heart.features.clarity_trend == expected):
                return False
        elif k == "head_clarity_trend":
            if not (head and head.features and head.features.clarity_trend == expected):
                return False
        elif k == "life_clarity_trend":
            if not (life and life.features and life.features.clarity_trend == expected):
                return False
        elif k == "heart_forks_min":
            if not (heart and heart.features and heart.features.forks >= int(expected)):
                return False
        elif k == "head_forks_min":
            if not (head and head.features and head.features.forks >= int(expected)):
                return False
        elif k == "life_forks_min":
            if not (life and life.features and life.features.forks >= int(expected)):
                return False
        elif k == "heart_breaks_min":
            if not (heart and heart.features and heart.features.breaks >= int(expected)):
                return False
        elif k == "head_breaks_min":
            if not (head and head.features and head.features.breaks >= int(expected)):
                return False
        elif k == "life_breaks_min":
            if not (life and life.features and life.features.breaks >= int(expected)):
                return False
        elif k == "total_forks_min":
            if total_forks < int(expected):
                return False
        elif k == "total_breaks_min":
            if total_breaks < int(expected):
                return False
        elif k == "aux_lines_min":
            if global_features.auxiliary_line_count < int(expected):
                return False
        elif k == "aux_lines_max":
            if global_features.auxiliary_line_count > int(expected):
                return False
        elif k == "head_life_relation":
            if global_features.head_life_relation != expected:
                return False
        elif k == "mingtang_state":
            if global_features.mingtang_state != expected:
                return False
        elif k == "is_simian_line":
            if global_features.is_simian_line != bool(expected):
                return False
        elif k == "is_chuan_palm":
            if global_features.is_chuan_palm != bool(expected):
                return False
        elif k == "hand_element_contains":
            if str(expected) not in hand_shape.hand_element:
                return False
        elif k == "handedness":
            if hand_shape.handedness != expected:
                return False
        elif k == "gender":
            if user_profile.gender != expected:
                return False
        elif k == "has_age":
            if (user_profile.age is not None) != bool(expected):
                return False
        elif k == "age_min":
            if user_profile.age is None or user_profile.age < int(expected):
                return False
        elif k == "age_max":
            if user_profile.age is None or user_profile.age > int(expected):
                return False
    return True


def _prototype_similarity(user_vec: dict[str, float], proto: dict[str, float], req_count: int) -> float:
    """Compute subspace RBF + cosine similarity in [0, 1] between user vector and card prototype."""
    shared_keys = [k for k in proto if k in user_vec]
    if not shared_keys:
        return 0.50

    u_arr = np.array([_norm_val(k, user_vec[k]) for k in shared_keys], dtype=np.float32)
    p_arr = np.array([_norm_val(k, float(proto[k])) for k in shared_keys], dtype=np.float32)

    # Gaussian RBF on normalized L2 distance captures exact magnitude closeness
    sq_dist = float(np.mean((u_arr - p_arr) ** 2))
    rbf = math.exp(-sq_dist / 0.14)

    # Blend with cosine similarity when multi-dimensional
    if len(shared_keys) >= 2:
        nu = float(np.linalg.norm(u_arr))
        np_ = float(np.linalg.norm(p_arr))
        cos = float(np.dot(u_arr, p_arr) / max(nu * np_, 1e-6)) if (nu > 1e-5 and np_ > 1e-5) else rbf
        score = 0.72 * rbf + 0.28 * max(0.0, cos)
    else:
        score = rbf

    # Modest specificity reward for cards matching strict structural conditions
    specificity_bonus = min(0.08, req_count * 0.025)
    return float(min(0.99, max(0.10, score + specificity_bonus)))


class CanonVectorRetriever:
    """Loads the multi-file classical palmistry canon and maps user palm vectors to Top-K cards."""

    def __init__(self, canon_dir: Path | None = None) -> None:
        self.canon_dir = canon_dir or DEFAULT_CANON_DIR
        self.cards: list[CanonCard] = self._load_all_cards()

    def _load_all_cards(self) -> list[CanonCard]:
        cards: list[CanonCard] = []
        if not self.canon_dir.exists():
            return cards
        for yaml_file in sorted(self.canon_dir.glob("*.yaml")):
            raw = yaml.safe_load(yaml_file.read_text(encoding="utf-8")) or {}
            for item in raw.get("cards", []):
                cards.append(
                    CanonCard(
                        id=str(item["id"]),
                        category=str(item["category"]),
                        title=str(item["title"]),
                        source=str(item["source"]),
                        quote=str(item["quote"]),
                        requires=dict(item.get("requires") or {}),
                        prototype={k: float(v) for k, v in (item.get("prototype") or {}).items()},
                        verdict=str(item["verdict"]),
                        prediction=str(item["prediction"]),
                        blind_spot=str(item["blind_spot"]),
                    )
                )
        return cards

    def retrieve(
        self,
        lines: dict[str, ClassifiedLineOut],
        hand_shape: HandShapeFeatures,
        global_features: PalmGlobalFeatures,
        user_profile: UserProfile | None = None,
        top_k: int = 12,
    ) -> list[RetrievedCanon]:
        profile = user_profile or UserProfile()
        user_vec = encode_user_features(lines, hand_shape, global_features)

        scored: list[RetrievedCanon] = []
        for card in self.cards:
            if not _satisfies_requires(card.requires, lines, hand_shape, global_features, profile):
                continue
            sim = _prototype_similarity(user_vec, card.prototype, len(card.requires))
            reason_dims = [k for k in card.prototype if k in user_vec][:3]
            reason = f"向量匹配度 {int(sim * 100)}%（依据：{', '.join(reason_dims) or '格局条件'}）"
            scored.append(RetrievedCanon(card=card, similarity=round(sim, 3), matched_reason=reason))

        scored.sort(key=lambda x: x.similarity, reverse=True)

        # Category-balanced selection so every aspect (heart, head, life, fate/pattern, shape, timing) is represented
        quotas = {
            "heart_line": 2,
            "head_line": 2,
            "life_line": 2,
            "fate_line": 1,
            "pattern": 2,
            "hand_shape": 2,
            "timing": 2,
        }
        selected: list[RetrievedCanon] = []
        picked_ids: set[str] = set()
        counts: dict[str, int] = {}

        # First pass: fulfill category quotas with top scoring cards
        for item in scored:
            cat = item.card.category
            if counts.get(cat, 0) < quotas.get(cat, 1):
                selected.append(item)
                picked_ids.add(item.card.id)
                counts[cat] = counts.get(cat, 0) + 1
            if len(selected) >= top_k:
                break

        # Second pass: backfill remaining slots by overall highest similarity
        if len(selected) < top_k:
            for item in scored:
                if item.card.id not in picked_ids:
                    selected.append(item)
                    picked_ids.add(item.card.id)
                if len(selected) >= top_k:
                    break

        selected.sort(key=lambda x: x.similarity, reverse=True)
        return selected[:top_k]

    @staticmethod
    def to_public_cards(retrieved: list[RetrievedCanon]) -> list[MatchedCanonCard]:
        return [
            MatchedCanonCard(
                canon_id=r.card.id,
                category=r.card.category,
                title=r.card.title,
                source=r.card.source,
                classical_quote=r.card.quote,
                similarity=r.similarity,
                matched_reason=r.matched_reason,
            )
            for r in retrieved
        ]
