"""Tests for mnemosyne.retrieval.scorer — pure scoring functions."""

import pytest

from mnemosyne.config import (
    AGENT_TOPIC_PENALTY,
    DECAY_FLOOR,
    DECAY_HALF_LIFE_DAYS,
    DECAY_MEMORY_THRESHOLD,
    INFERENCE_DISCOUNT,
    PROVENANCE_WEIGHTS,
)
from mnemosyne.retrieval.scorer import (
    compute_agent_topic_penalty,
    compute_composite_score,
    compute_decay_strength,
    compute_inference_discount,
    compute_provenance_weight,
)


class TestComputeDecayStrength:
    """Age nudges, and never decides."""

    def test_nothing_decays_among_few_memories(self):
        assert compute_decay_strength(0.1, 9999, DECAY_MEMORY_THRESHOLD - 1) == 1.0

    def test_the_effect_grows_with_the_number_of_memories(self):
        strengths = [compute_decay_strength(0.5, 30, count) for count in (100, 400, 1000)]
        assert strengths == sorted(set(strengths), reverse=True)
        assert compute_decay_strength(0.5, 30, 5000) == strengths[-1]

    def test_half_of_what_age_can_take_is_gone_after_the_half_life(self):
        assert compute_decay_strength(0.5, 0, 1000) == 1.0
        assert compute_decay_strength(0.0, DECAY_HALF_LIFE_DAYS, 1000) == pytest.approx(
            (1 + DECAY_FLOOR) / 2)

    def test_what_is_important_ages_more_slowly_and_nothing_falls_under_the_floor(self):
        assert compute_decay_strength(0.8, 90, 1000) > compute_decay_strength(0.2, 90, 1000)
        assert compute_decay_strength(0.0, 100_000, 1000) == pytest.approx(DECAY_FLOOR)


class TestComputeProvenanceWeight:
    """Tests for provenance weight lookup."""

    def test_all_known_provenances(self):
        """Each known provenance returns its configured weight."""
        for key, expected in PROVENANCE_WEIGHTS.items():
            assert compute_provenance_weight(key) == expected

    def test_unknown_provenance_returns_default(self):
        """Unknown provenance returns 0.5."""
        assert compute_provenance_weight("unknown_source") == 0.5
        assert compute_provenance_weight("") == 0.5


class TestComputeInferenceDiscount:
    """Tests for inference discount by note type."""

    def test_observation_full_weight(self):
        assert compute_inference_discount("observation") == 1.0

    def test_inference_discounted(self):
        assert compute_inference_discount("inference") == INFERENCE_DISCOUNT

    def test_unknown_type_full_weight(self):
        assert compute_inference_discount("something_else") == 1.0
        assert compute_inference_discount("") == 1.0


class TestComputeCompositeScore:
    """Tests for composite score multiplication."""

    def test_all_ones(self):
        """All factors at 1.0 → score equals rrf_score."""
        assert compute_composite_score(0.5, 1.0, 1.0, 1.0) == 0.5

    def test_product_of_factors(self):
        """Composite is the product of all inputs."""
        result = compute_composite_score(0.8, 0.9, 0.7, 0.6)
        expected = 0.8 * 0.9 * 0.7 * 0.6
        assert abs(result - expected) < 1e-9

    def test_zero_rrf_score(self):
        """Zero RRF score → zero composite regardless of other factors."""
        assert compute_composite_score(0.0, 0.9, 0.8, 0.7) == 0.0

    def test_zero_any_factor(self):
        """Any zero factor → zero composite."""
        assert compute_composite_score(0.5, 0.0, 0.8, 0.7) == 0.0
        assert compute_composite_score(0.5, 0.8, 0.0, 0.7) == 0.0
        assert compute_composite_score(0.5, 0.8, 0.7, 0.0) == 0.0


class TestComputeAgentTopicPenalty:
    """Tests for the agent-introduced topic decay penalty."""

    def test_flagged_note_penalized(self):
        assert compute_agent_topic_penalty("n1", {"n1", "n2"}) == AGENT_TOPIC_PENALTY

    def test_flagged_note_halves_score(self):
        assert compute_agent_topic_penalty("n1", {"n1"}) == 0.5

    def test_unflagged_note_unpenalized(self):
        assert compute_agent_topic_penalty("n3", {"n1", "n2"}) == 1.0

    def test_empty_flagged_set(self):
        assert compute_agent_topic_penalty("n1", set()) == 1.0

    def test_none_flagged_set(self):
        assert compute_agent_topic_penalty("n1", None) == 1.0

    def test_accepts_list(self):
        assert compute_agent_topic_penalty("n1", ["n1"]) == AGENT_TOPIC_PENALTY


class TestCompositeScoreQValueAndPenalty:
    """Q-value is additive; the agent topic penalty is multiplicative."""

    def test_q_boost_is_additive(self):
        result = compute_composite_score(0.5, 1.0, 1.0, 1.0, q_boost=0.2)
        assert abs(result - 0.7) < 1e-9

    def test_negative_q_boost_subtracts(self):
        result = compute_composite_score(0.5, 1.0, 1.0, 1.0, q_boost=-0.2)
        assert abs(result - 0.3) < 1e-9

    def test_q_boost_defaults_to_zero(self):
        assert compute_composite_score(0.5, 0.9, 0.8, 0.7) == (
            compute_composite_score(0.5, 0.9, 0.8, 0.7, q_boost=0.0)
        )

    def test_agent_topic_penalty_halves_base(self):
        full = compute_composite_score(0.8, 0.9, 0.7, 0.6)
        penalized = compute_composite_score(
            0.8, 0.9, 0.7, 0.6, agent_topic_penalty=0.5
        )
        assert abs(penalized - full * 0.5) < 1e-9

    def test_penalty_applies_before_q_boost(self):
        """The boost is added after the multipliers, so it is not halved."""
        result = compute_composite_score(
            0.5, 1.0, 1.0, 1.0, q_boost=0.2, agent_topic_penalty=0.5
        )
        assert abs(result - (0.25 + 0.2)) < 1e-9

    def test_q_boost_survives_zero_base(self):
        """A relevant memory zeroed by multipliers still keeps its Q signal."""
        result = compute_composite_score(0.5, 0.0, 1.0, 1.0, q_boost=0.2)
        assert abs(result - 0.2) < 1e-9
