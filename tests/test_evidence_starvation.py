"""Regression tests for the Evidence Filter's starvation guard.

The bug these pin down: RERANK_MIN_SCORE is a RANKING heuristic that was being
used as an ABSOLUTE GATE. For a vaguely-worded but perfectly valid question
("Is there anything about this patient's pain medication we should be concerned
about?") every retrieved chunk scored below it, so the Answer Generator received
no retrieved grounding at all and answered from parametric knowledge, citing the
injected patient record for drug facts the record does not contain.

Observed live on eval question care_mgr_04: 23 retrieved -> 10 deduped -> 1 kept
(the patient record alone), RAGAS faithfulness 0.5217, reviewer passed it.
"""
import pytest

from agents import evidence_filter as EF
from models.schemas import Evidence


def _ev(title: str, score: float | None = None, source: str = "fda_label") -> Evidence:
    return Evidence(source=source, title=title, text=f"text of {title}", score=score)


class _StubReranker:
    """Scores every item below RERANK_MIN_SCORE but keeps a stable ORDER."""

    def __init__(self, available=True, scores=None):
        self._available, self._scores = available, scores

    def is_available(self):
        return self._available

    def rerank(self, query, items, top_k=None):
        out = []
        for i, e in enumerate(items):
            e.score = self._scores[i] if self._scores else 0.001 * (len(items) - i)
            out.append(e)
        out.sort(key=lambda x: x.score or 0.0, reverse=True)
        return out if top_k is None else out[:top_k]


@pytest.fixture
def stub_cross_encoder(monkeypatch):
    def _apply(**kw):
        monkeypatch.setattr(EF, "reranker", _StubReranker(**kw))
    return _apply


def test_guard_keeps_top_ranked_when_every_score_is_below_threshold(stub_cross_encoder):
    """The core bug: all-below-threshold must not mean zero evidence."""
    stub_cross_encoder()
    state = {"query": "anything concerning about this patient's pain medication?",
             "raw_evidence": [_ev(f"naproxen chunk {i}") for i in range(6)]}
    out = EF.evidence_filter_node(state)
    kept = out["filtered_evidence"]
    assert len(kept) == EF.STARVED_KEEP, "guard must keep STARVED_KEEP items, not zero"
    assert all(e.source == "fda_label" for e in kept)


def test_guard_is_recorded_in_the_trace(stub_cross_encoder):
    """A silent rescue is as bad as a silent failure - the rate must be measurable."""
    stub_cross_encoder()
    state = {"query": "q", "raw_evidence": [_ev(f"c{i}") for i in range(4)]}
    trace = EF.evidence_filter_node(state)["trace"]
    assert any("STARVED" in line for line in trace), trace


def test_guard_does_not_fire_when_items_clear_the_threshold(stub_cross_encoder):
    """Normal path must be untouched - no behaviour change for healthy queries."""
    stub_cross_encoder(scores=[0.9, 0.8, 0.7])
    state = {"query": "warfarin warnings", "raw_evidence": [_ev(f"c{i}") for i in range(3)]}
    out = EF.evidence_filter_node(state)
    assert len(out["filtered_evidence"]) == 3
    assert not any("STARVED" in l for l in out["trace"])


def test_guard_cannot_invent_evidence_from_an_empty_retrieval(stub_cross_encoder):
    """Empty retrieval must stay empty - that is the honest signal, not starvation."""
    stub_cross_encoder()
    out = EF.evidence_filter_node({"query": "q", "raw_evidence": []})
    assert out["filtered_evidence"] == []
    assert not any("STARVED" in l for l in out["trace"])


def test_guard_does_not_rethreshold_through_the_bi_encoder_bar(stub_cross_encoder):
    """The first cut of this guard called _fallback_order(), which re-filters on
    BI_ENCODER_THRESHOLD (0.30). By then rerank() has overwritten .score with
    cross-encoder values, so every item failed that unrelated bar and the guard
    fired yet still kept nothing. Pin the corrected behaviour."""
    stub_cross_encoder()
    assert EF.RERANK_MIN_SCORE < EF.BI_ENCODER_THRESHOLD, "premise of this test"
    state = {"query": "q", "raw_evidence": [_ev(f"c{i}") for i in range(5)]}
    kept = EF.evidence_filter_node(state)["filtered_evidence"]
    assert kept, "guard must not re-apply BI_ENCODER_THRESHOLD to cross-encoder scores"
    assert all((e.score or 0.0) < EF.BI_ENCODER_THRESHOLD for e in kept), \
        "these are exactly the items the old code dropped"


def test_patient_record_still_injected_alongside_rescued_evidence(stub_cross_encoder):
    """The starvation case is where grounding matters most: the patient record must
    still lead, and the rescued drug evidence must sit behind it."""
    stub_cross_encoder()
    state = {"query": "pain medication concerns", "intent": "medication_info",
             # build_patient_evidence() returns None for a patient with no clinical
             # facts, so the record needs real content for this test to mean anything.
             "patient_context": {"patient_id": "p1", "name": "Test Patient",
                                 "age": 90, "gender": "male",
                                 "conditions_json": [{"display": "Coronary Heart Disease"}],
                                 "medications_json": [{"display": "Naproxen sodium 220 MG",
                                                       "status": "active"}]},
             "raw_evidence": [_ev(f"c{i}") for i in range(5)]}
    kept = EF.evidence_filter_node(state)["filtered_evidence"]
    assert kept[0].source == "patient_record", "patient record must be [1]"
    assert any(e.source == "fda_label" for e in kept[1:]), \
        "drug facts need a source of their own, or they get attributed to [1]"
