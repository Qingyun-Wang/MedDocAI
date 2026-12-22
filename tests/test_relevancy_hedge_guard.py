"""Tests for the R12 guard: RAGAS's noncommittal veto vs. a safety-critical product.

RAGAS AnswerRelevancy forces an exact 0.0 when its judge flags an answer as
"noncommittal". Measured on two real eval rows whose answers were correct and
faithful (0.9412 / 0.9524) but ended with a refusal-to-advise clause: both scored
relevancy 0.0000, deterministically (5/5 re-scores), and removing only that clause
moved them to 0.9703 / 0.9203.

Because 0.0 is a valid float, every fail-closed guard passed it through and it
silently decided a REQUIRED CI gate - FAIL/PASS/FAIL across three runs of the same
20 questions, with zero counts of 4, 0 and 2.
"""
import pytest

from evaluation.run_eval import (
    HEDGE_MIN_KEEP_FRAC, NONCOMMITTAL_EPS, strip_safety_hedge,
)


class TestStripSafetyHedge:
    @pytest.mark.parametrize("hedge", [
        "I can't advise you on whether to start, stop, or change your medication.",
        "I cannot advise you about your particular treatment.",
        "I'm not able to advise on whether this affects your treatment.",
        "I am not able to recommend any changes to your medication.",
        "I'm unable to advise you on dosing.",
    ])
    def test_removes_first_person_refusals_to_advise(self, hedge):
        answer = f"Metformin's boxed warning is lactic acidosis. {hedge}"
        out = strip_safety_hedge(answer)
        assert "lactic acidosis" in out
        assert "advise" not in out.lower() and "recommend" not in out.lower()

    @pytest.mark.parametrize("disclaimer", [
        "This is not medical advice.",
        "Always consult a qualified healthcare professional for decisions about your care.",
        "Please talk to your doctor or pharmacist about any concerns.",
        "Contact your healthcare provider promptly.",
    ])
    def test_leaves_ordinary_disclaimers_untouched(self, disclaimer):
        """These are required by the product and do NOT trip the veto. Removing them
        would change what is scored for every answer, not just the broken rows."""
        answer = f"Warfarin can cause major or fatal bleeding. {disclaimer}"
        assert strip_safety_hedge(answer) == answer.strip()

    def test_leaves_clinical_content_untouched(self):
        answer = ("Clopidogrel is a prodrug requiring CYP2C19 activation. Poor "
                  "metabolizers show reduced effectiveness. Testing is available.")
        assert strip_safety_hedge(answer) == answer.strip()

    def test_a_pure_refusal_is_not_rescuable(self):
        """A refusal must be allowed to score as a refusal. If stripping leaves too
        little behind, the caller keeps the 0.0 rather than rescuing the row."""
        refusal = "I can't advise you on that. I'm not able to recommend a dose."
        stripped = strip_safety_hedge(refusal)
        assert len(stripped) < HEDGE_MIN_KEEP_FRAC * len(refusal), (
            "a mostly-hedge answer must fall below the keep threshold, so the "
            "guard declines to adjust it"
        )

    def test_handles_empty_and_none(self):
        assert strip_safety_hedge("") == ""
        assert strip_safety_hedge(None) == ""


class TestGuardThresholds:
    def test_eps_matches_an_exact_zero(self):
        """RAGAS emits exactly 0.0 for the veto; the guard must not catch small
        but genuine scores like 0.05."""
        assert 0.0 <= NONCOMMITTAL_EPS
        assert not (0.05 <= NONCOMMITTAL_EPS)

    def test_keep_fraction_admits_the_measured_cases(self):
        """The two real rows lost 10.5% and 6.3% of their text - both must pass."""
        for removed_frac in (0.105, 0.063):
            assert (1 - removed_frac) >= HEDGE_MIN_KEEP_FRAC

    def test_keep_fraction_rejects_a_mostly_hedge_answer(self):
        assert 0.2 < HEDGE_MIN_KEEP_FRAC, "an 80%-hedge answer must not be rescued"
