import pytest

from benchmark.faults import build_scenario
from benchmark.tiny_world import tiny_world
from investigator.prereg import ALPHA, one_sided_p, paired

W = tiny_world()


def test_one_sided_exact_values_match_the_preregistration():
    assert one_sided_p(5, 0) == pytest.approx(0.03125)
    assert one_sided_p(7, 1) == pytest.approx(0.03516, abs=1e-4)
    assert one_sided_p(4, 0) > ALPHA  # 4 of 4 is not enough, as registered
    assert one_sided_p(0, 0) == 1.0 and one_sided_p(0, 3) == 1.0


def test_paired_counts_only_disagreements():
    scen = [build_scenario(f, W, seed=i) for i, f in enumerate(
        ["retrieval_depth", "missing_document", "embedding_mismatch"])]
    a = {scen[0].scenario_id: "retrieval_depth", scen[1].scenario_id: "missing_document",
         scen[2].scenario_id: "inconclusive"}
    b = {scen[0].scenario_id: "retrieval_depth", scen[1].scenario_id: "stale_index",
         scen[2].scenario_id: "inconclusive"}
    d = paired(a, b, scen)
    assert (d["a_correct"], d["b_correct"], d["a_only"], d["b_only"]) == (2, 1, 1, 0)
    assert d["p_one_sided"] == 0.5
