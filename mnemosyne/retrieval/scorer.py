"""Pure scoring functions for Mnemosyne retrieval pipeline.

All functions are stateless and depend only on config constants.
Formulas from mnemosyne_architecture_spec.md.
"""

import logging
from math import exp

from collections.abc import Container

from mnemosyne.config import (
    AGENT_TOPIC_PENALTY,
    COLBERT_BLEND_WEIGHT,
    COLBERT_MIN_SPREAD,
    CORRECTION_PROVENANCE_WEIGHT,
    DECAY_ACCESS_BOOST,
    DECAY_HIGH_IMPORTANCE_FLOOR,
    DECAY_HIGH_IMPORTANCE_THRESHOLD,
    DECAY_IMPORTANCE_FACTOR,
    DECAY_LAMBDA_BASE,
    DECAY_MEMORY_THRESHOLD,
    DECAY_RAMP_MAX,
    IMPORTANCE_EMOTIONAL_WEIGHT,
    IMPORTANCE_FREQUENCY_RATE,
    IMPORTANCE_FREQUENCY_WEIGHT,
    INFERENCE_DISCOUNT,
    PROVENANCE_WEIGHTS,
    SURFACING_FATIGUE_RATE,
)

logger = logging.getLogger(__name__)


def compute_importance(emotional_weight: float, occasions: int = 1) -> float:
    """Compute importance from emotional weight and how often it came up.

    A note always counts as mentioned at least once, so the result is above
    zero even for a neutral note that has no session attached. An occasion is a
    distinct pair of session and day.
    """
    frequency = 1 - exp(-IMPORTANCE_FREQUENCY_RATE * max(occasions, 1))
    return (
        emotional_weight * IMPORTANCE_EMOTIONAL_WEIGHT
        + frequency * IMPORTANCE_FREQUENCY_WEIGHT
    )


def compute_decay_strength(
    importance: float,
    days_since_access: float,
    access_count: int,
    total_memories: int,
) -> float:
    """Compute Ebbinghaus-style memory decay strength.

    Returns 1.0 (no decay) when total_memories < DECAY_MEMORY_THRESHOLD.
    Ramps linearly from threshold to DECAY_RAMP_MAX. High-importance
    memories are protected by a floor value.
    """
    if total_memories < DECAY_MEMORY_THRESHOLD:
        return 1.0

    ramp = min(1.0, total_memories / DECAY_RAMP_MAX)
    lambda_eff = DECAY_LAMBDA_BASE * (1 - importance * DECAY_IMPORTANCE_FACTOR) * ramp

    strength = (
        importance
        * exp(-lambda_eff * days_since_access)
        * (1 + DECAY_ACCESS_BOOST * access_count)
    )

    if importance >= DECAY_HIGH_IMPORTANCE_THRESHOLD:
        strength = max(strength, DECAY_HIGH_IMPORTANCE_FLOOR)

    return max(strength, 0.0)


def compute_provenance_weight(provenance: str, is_correction: bool = False) -> float:
    """Return scoring weight for a given provenance type.

    Corrections typed by the user carry full weight whatever their provenance.
    Unknown provenance values return 0.5 as a defensive default.
    """
    if is_correction:
        return CORRECTION_PROVENANCE_WEIGHT
    return PROVENANCE_WEIGHTS.get(provenance, 0.5)


def compute_surfacing_fatigue(times_surfaced: int) -> float:
    """Compute surfacing fatigue discount.

    Monotonically decreasing: 1.0 at 0, ~0.91 at 1, ~0.83 at 2, etc.
    """
    return 1.0 / (1.0 + SURFACING_FATIGUE_RATE * times_surfaced)


def compute_inference_discount(note_type: str) -> float:
    """Return scoring discount based on note type.

    Observations get full weight (1.0), inferences are discounted.
    Unknown types default to 1.0.
    """
    if note_type == "inference":
        return INFERENCE_DISCOUNT
    return 1.0


def compute_agent_topic_penalty(
    note_id: str, flagged_ids: Container[str] | None
) -> float:
    """Return the penalty for notes on agent-introduced topics.

    Notes whose topic keeps resurfacing without organic user mention are
    flagged for decay and have their score halved.
    """
    if not flagged_ids:
        return 1.0
    return AGENT_TOPIC_PENALTY if note_id in flagged_ids else 1.0


def compute_composite_score(
    rrf_score: float,
    decay: float,
    provenance: float,
    fatigue: float,
    inference_discount: float,
    q_boost: float = 0.0,
    agent_topic_penalty: float = 1.0,
) -> float:
    """Combine all scoring factors into a single composite score.

    Multiplicative factors scale the fused rank score; the learned Q-value is
    added on top rather than multiplied, so one bad Q-value can never zero out
    an otherwise relevant memory.
    """
    base = (
        rrf_score
        * decay
        * provenance
        * fatigue
        * inference_discount
        * agent_topic_penalty
    )
    return base + q_boost


def scale_by_max(values: dict[str, float]) -> dict[str, float]:
    """Scale non-negative scores so the best is 1.0, keeping their proportions."""
    top = max(values.values(), default=0.0)
    if top <= 0.0:
        return {key: 0.0 for key in values}
    return {key: value / top for key, value in values.items()}


def scale_colbert(values: dict[str, float]) -> dict[str, float]:
    """Stretch ColBERT scores onto [0, 1], with the best candidate at 1.0.

    MaxSim scores of related texts sit in a narrow band far from zero, so the
    differences between candidates carry the information rather than the raw
    values. When the whole band is narrower than COLBERT_MIN_SPREAD the
    candidates are near-ties and are kept close together instead of being
    pulled apart to the ends of the range.
    """
    if not values:
        return {}
    low, high = min(values.values()), max(values.values())
    spread = max(high - low, abs(high) * COLBERT_MIN_SPREAD)
    if spread <= 0.0:
        return {key: 1.0 for key in values}
    return {key: 1.0 - (high - value) / spread for key, value in values.items()}


def compute_final_score(
    composite: float, colbert: float | None = None, q_boost: float = 0.0
) -> float:
    """Combine scaled composite and ColBERT scores with the learned Q-value boost.

    Both scores are expected on [0, 1], the scale the boost and its clamp are
    designed for. Without a ColBERT score the composite stands alone.
    """
    if colbert is None:
        return composite + q_boost
    return (
        COLBERT_BLEND_WEIGHT * colbert
        + (1 - COLBERT_BLEND_WEIGHT) * composite
        + q_boost
    )
