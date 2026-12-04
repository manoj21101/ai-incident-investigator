import json

import pytest

from benchmark.faults import (
    CONFOUNDERS,
    FAULT_IS_INCIDENT,
    FAULT_TYPES,
    build_scenario,
    build_scenarios,
    make_world,
    recipe_key,
    scenario_id,
)
from benchmark.grid import R, all_recipes, assign_splits, base_recipes, grid_recipes
from benchmark.schemas import EVIDENCE_LEVELS, Scenario
from benchmark.tiny_world import DOCS, QUESTIONS, tiny_world
from investigator.diagnosis import truth_label
from target_app.embedder import HashingEmbedder

WORLD = tiny_world()


def test_recipe_inventory_matches_the_design():
    assert len(base_recipes()) == 5 and len(grid_recipes()) == 21 and len(all_recipes()) == 26
    keys = [r.key() for r in all_recipes()]
    assert len(set(keys)) == len(keys)
    confounded = [r for r in grid_recipes() if r.confounder]
    controls = [r for r in all_recipes() if not FAULT_IS_INCIDENT[r.fault_type]]
    assert len(confounded) == 7 and len(controls) == 7  # no_fault, red_herring, 5 harmless


def test_base_recipes_keep_the_ids_recorded_before_parameters_existed():
    for r in base_recipes():
        assert r.key() == f"{r.fault_type}:0"
        assert scenario_id(r.fault_type, 0) == scenario_id(r.fault_type, r.seed, "full", {}, None)
    assert recipe_key("retrieval_depth", 0, {"top_k": 2}) == "retrieval_depth:0:top_k=2"
    assert recipe_key("missing_document", 1, {"n_missing": 3}, "chunk128", "metrics_only") == \
        "missing_document:1:n_missing=3:confounder=chunk128:metrics_only"


def test_every_scenario_id_is_unique_and_opaque_across_recipes_and_levels():
    ids = [scenario_id(r.fault_type, r.seed, lvl, r.params_dict, r.confounder)
           for r in all_recipes() for lvl in EVIDENCE_LEVELS]
    assert len(ids) == 52 and len(set(ids)) == 52
    for i in ids:
        assert i.startswith("inc-") and len(i) == 12


def test_splits_are_deterministic_stratified_and_cover_every_family():
    splits = assign_splits(all_recipes())
    assert splits == assign_splits(list(reversed(all_recipes())))  # order does not matter
    assert set(splits.values()) == {"dev", "test"}
    for family in ("retrieval_depth", "missing_document", "embedding_mismatch", "control"):
        members = [r for r in all_recipes()
                   if (r.fault_type if FAULT_IS_INCIDENT[r.fault_type] else "control") == family]
        values = {splits[r.key()] for r in members}
        assert values == {"dev", "test"}, family
    test_share = sum(v == "test" for v in splits.values()) / len(splits)
    assert 0.25 <= test_share <= 0.40


def test_both_levels_of_an_incident_share_split_label_and_a_single_injection():
    pair = build_scenarios("retrieval_depth", WORLD, 0, {"top_k": 2}, None, EVIDENCE_LEVELS, "test")
    assert [s.evidence_level for s in pair] == list(EVIDENCE_LEVELS)
    assert pair[0].split == pair[1].split == "test"
    assert pair[0].label == pair[1].label and pair[0].scenario_id != pair[1].scenario_id
    assert pair[0].evidence.observed_metrics.recall_at_k == pair[1].evidence.observed_metrics.recall_at_k


def test_parameters_change_the_injected_fault():
    depth = build_scenario("retrieval_depth", WORLD, params={"top_k": 3})
    assert depth.evidence.serving_config["top_k"] == 3 and depth.label.params == {"top_k": 3}
    missing = build_scenario("missing_document", WORLD, params={"n_missing": 3})
    ev = missing.evidence
    assert len(ev.baseline_manifest.doc_ids) - len(ev.index_manifest.doc_ids) == 3
    salted = build_scenario("embedding_mismatch", WORLD, params={"wrong_salt": "b"})
    assert salted.evidence.query_embedder_name == "hashing-256-b"
    default = build_scenario("embedding_mismatch", WORLD)
    assert default.evidence.query_embedder_name == "hashing-256-other"


def test_alternative_wrong_embedders_need_a_factory():
    plain = make_world(DOCS, QUESTIONS, HashingEmbedder(), HashingEmbedder(salt="other"))
    with pytest.raises(ValueError, match="alternative wrong embedders"):
        build_scenario("embedding_mismatch", plain, params={"wrong_salt": "b"})


@pytest.mark.parametrize("name", sorted(CONFOUNDERS))
def test_a_confounder_is_visible_in_full_evidence_but_the_truth_is_the_real_fault(name):
    s = build_scenario("retrieval_depth", WORLD, confounder=name)
    cfg, base = s.evidence.serving_config, s.evidence.baseline_config
    assert cfg["top_k"] == 1 and cfg["chunk_size"] == CONFOUNDERS[name]["chunk_size"] != base["chunk_size"]
    assert s.label.fault_type == "retrieval_depth" and s.label.confounder == name
    assert truth_label(s.label.fault_type) == "retrieval_depth" and "confounder" in s.label.root_cause
    hidden = build_scenario("retrieval_depth", WORLD, confounder=name, level="metrics_only")
    assert hidden.evidence.serving_config is None and name not in hidden.evidence.model_dump_json()


def test_unknown_confounder_is_rejected():
    with pytest.raises(ValueError, match="unknown confounder"):
        build_scenario("retrieval_depth", WORLD, confounder="nope")


def test_harmless_change_is_a_control_with_the_change_applied():
    s = build_scenario("harmless_change", WORLD, params={"top_k": 8})
    assert truth_label("harmless_change") == "no_incident" and not s.label.is_incident
    assert s.evidence.serving_config["top_k"] == 8 and s.evidence.baseline_config["top_k"] == 5
    c = build_scenario("harmless_change", WORLD, params={"chunk_size": 256})
    assert c.evidence.serving_config["chunk_size"] == 256
    assert c.evidence.index_manifest.built_with_index_hash == c.evidence.serving_index_hash


@pytest.mark.parametrize("recipe", all_recipes(), ids=lambda r: r.key())
def test_every_recipe_builds_deterministically_in_the_tiny_world(recipe):
    args = (recipe.fault_type, WORLD, recipe.seed, recipe.params_dict, recipe.confounder)
    a = build_scenarios(*args, levels=EVIDENCE_LEVELS)
    b = build_scenarios(*args, levels=EVIDENCE_LEVELS)
    assert [s.model_dump_json() for s in a] == [s.model_dump_json() for s in b]
    assert Scenario.model_validate_json(a[0].model_dump_json()) == a[0]
    assert json.loads(a[1].model_dump_json())["evidence"]["serving_config"] is None
