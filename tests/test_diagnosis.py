import pytest
from pydantic import ValidationError

from investigator.diagnosis import ROOT_CAUSE_DEFINITIONS, ROOT_CAUSES, Diagnosis, truth_label


def diag(**over):
    base = {
        "verdict": "retrieval_depth",
        "hypotheses": [
            {"cause": "retrieval_depth", "confidence": 0.8, "evidence": ["serving_config"]},
            {"cause": "missing_document", "confidence": 0.1, "evidence": []},
        ],
        "summary": "top_k dropped.",
    }
    base.update(over)
    return base


def test_valid_diagnosis_parses():
    d = Diagnosis.model_validate(diag())
    assert d.verdict == "retrieval_depth" and len(d.hypotheses) == 2


def test_every_label_has_a_definition():
    assert set(ROOT_CAUSES) == set(ROOT_CAUSE_DEFINITIONS)


def test_rejects_unknown_cause_and_bad_confidence():
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(diag(verdict="cosmic_rays"))
    bad = diag(hypotheses=[{"cause": "retrieval_depth", "confidence": 1.5, "evidence": []}])
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(bad)


def test_rejects_duplicates_too_many_and_empty_hypotheses():
    dup = [{"cause": "retrieval_depth", "confidence": 0.5, "evidence": []}] * 2
    with pytest.raises(ValidationError, match="distinct"):
        Diagnosis.model_validate(diag(hypotheses=dup))
    four = [{"cause": c, "confidence": 0.4 - i * 0.1, "evidence": []}
            for i, c in enumerate(["retrieval_depth", "missing_document", "stale_index", "no_incident"])]
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(diag(hypotheses=four))
    with pytest.raises(ValidationError):
        Diagnosis.model_validate(diag(hypotheses=[]))


def test_rejects_unordered_confidence():
    hyps = [{"cause": "retrieval_depth", "confidence": 0.2, "evidence": []},
            {"cause": "missing_document", "confidence": 0.7, "evidence": []}]
    with pytest.raises(ValidationError, match="non-increasing"):
        Diagnosis.model_validate(diag(hypotheses=hyps))


def test_verdict_must_match_top_hypothesis_unless_abstaining():
    with pytest.raises(ValidationError, match="verdict must equal"):
        Diagnosis.model_validate(diag(verdict="missing_document"))
    ok = Diagnosis.model_validate(diag(verdict="inconclusive"))
    assert ok.verdict == "inconclusive"


def test_truth_label_mapping():
    assert truth_label("no_fault") == "no_incident"
    assert truth_label("red_herring") == "no_incident"
    for fault in ("retrieval_depth", "missing_document", "embedding_mismatch", "stale_index"):
        assert truth_label(fault) == fault
    with pytest.raises(ValueError):
        truth_label("made_up")
