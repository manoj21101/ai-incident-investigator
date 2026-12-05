import json

import pytest

from benchmark.faults import (
    CONFOUNDERS,
    FAULT_IS_INCIDENT,
    TEST_ONLY_FAULTS,
    DriftedEmbedder,
    build_scenario,
    build_scenarios,
    make_world,
    older_draft,
    recipe_key,
    scenario_id,
)
from benchmark.grid import (
    all_recipes,
    assign_splits,
    base_recipes,
    grid_recipes,
    held_out_recipes,
    split_map,
    v2_recipes,
)
from benchmark.schemas import EVIDENCE_LEVELS, Scenario
from benchmark.tiny_world import DOCS, QUESTIONS, tiny_world
from investigator.diagnosis import truth_label
from target_app.embedder import HashingEmbedder

WORLD = tiny_world()


def test_recipe_inventory_matches_the_design():
    assert len(base_recipes()) == 5 and len(grid_recipes()) == 21 and len(v2_recipes()) == 26
    assert len(held_out_recipes()) == 28 and len(all_recipes()) == 54
    keys = [r.key() for r in all_recipes()]
    assert len(set(keys)) == len(keys)
    confounded = [r for r in grid_recipes() if r.confounder]
    controls = [r for r in v2_recipes() if not FAULT_IS_INCIDENT[r.fault_type]]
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
    assert len(ids) == 108 and len(set(ids)) == 108
    for i in ids:
        assert i.startswith("inc-") and len(i) == 12


def test_splits_are_deterministic_stratified_and_cover_every_family():
    splits = assign_splits(v2_recipes())
    assert splits == assign_splits(list(reversed(v2_recipes())))  # order does not matter
    assert set(splits.values()) == {"dev", "test"}
    for family in ("retrieval_depth", "missing_document", "embedding_mismatch", "control"):
        members = [r for r in v2_recipes()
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
    assert cfg["top_k"] == 1
    for field, value in CONFOUNDERS[name].items():
        assert cfg[field] == value != base[field]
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


# The 34 dev scenario ids that l0-v1 was run and read on. Adding recipes must never move one.
FROZEN_DEV_IDS = sorted(["inc-06cbeb93", "inc-093611fd", "inc-0d1a10d1", "inc-0e3f417c", "inc-1a74ab0c", "inc-1b2aba82", "inc-2ffec12c", "inc-4e9dc9d9", "inc-53a1d4f4", "inc-55fec34c", "inc-5da7cec0", "inc-5efa57fe", "inc-5ff1f209", "inc-619347da", "inc-628f9853", "inc-6d341d19", "inc-7180de97", "inc-7f73a606", "inc-87f99f80", "inc-8adcd20f", "inc-917b3064", "inc-96405c28", "inc-9d5d3b4c", "inc-ad71f95c", "inc-bc8e4591", "inc-c0495c2f", "inc-d3af969c", "inc-da2f3831", "inc-e3f4d142", "inc-e72706ab", "inc-f220df1f", "inc-f8cf826e", "inc-fa21b40e", "inc-fc3e0c93"])
EXCLUDED_DEV_KEYS = {"retrieval_depth:0:top_k=2:confounder=chunk128"}  # fails ADR 004, never written


def ids_for(recipes):
    return sorted(scenario_id(r.fault_type, r.seed, lvl, r.params_dict, r.confounder)
                  for r in recipes for lvl in EVIDENCE_LEVELS)


def test_dev_split_is_frozen_and_every_extension_is_test():
    splits = split_map()
    dev = [r for r in all_recipes() if splits[r.key()] == "dev" and r.key() not in EXCLUDED_DEV_KEYS]
    assert ids_for(dev) == FROZEN_DEV_IDS
    assert all(splits[r.key()] == "test" for r in held_out_recipes())
    assert {k: v for k, v in splits.items() if k in {r.key() for r in v2_recipes()}} == \
        assign_splits(v2_recipes())  # the v2 assignment is untouched


def test_unseen_families_appear_only_in_test_with_existing_truth_labels():
    splits = split_map()
    for r in all_recipes():
        if r.fault_type in TEST_ONLY_FAULTS:
            assert splits[r.key()] == "test"
    assert truth_label("embedding_drift") == "embedding_mismatch"
    assert truth_label("stale_corpus") == "stale_index"


def test_test_split_has_at_least_five_incidents_per_family():
    splits = split_map()
    fam = lambda r: r.fault_type if FAULT_IS_INCIDENT[r.fault_type] else "control"
    counts: dict[str, int] = {}
    for r in all_recipes():
        if splits[r.key()] == "test":
            counts[fam(r)] = counts.get(fam(r), 0) + 1
    assert set(counts) == {"retrieval_depth", "missing_document", "embedding_mismatch", "control",
                           "embedding_drift", "stale_corpus"}
    assert all(5 <= n <= 8 for n in counts.values()), counts


def test_drifted_embedder_interpolates_and_looks_like_a_revision_pin():
    healthy, other = HashingEmbedder(), HashingEmbedder(salt="x")
    texts = ["zebra limits", "otter retry"]
    same = DriftedEmbedder(healthy, other, 0.0, "x").embed(texts)
    assert (abs(same - healthy.embed(texts)) < 1e-6).all()
    d = DriftedEmbedder(healthy, other, 0.8, "x")
    v = d.embed(texts)
    assert v.shape == (2, healthy.dim) and abs((v ** 2).sum(axis=1) - 1).max() < 1e-5
    assert d.name.startswith("hashing-256@") and "drift" not in d.name


def test_older_draft_keeps_only_the_first_paragraph():
    assert older_draft("# Title\n\nBody one.\n\nBody two.") == "# Title"
    assert older_draft("one paragraph only") == "one paragraph only"


def test_stale_corpus_shrinks_some_documents_without_changing_config_hashes():
    from target_app.eval_schema import EvalQuestion
    docs = {n: f"# {n}\n\n" + f"{n} body text " * 60 for n in ("alpha", "beta", "gamma")}
    qs = [EvalQuestion(id=n, question=f"{n} body?", gold_doc_ids=[n], gold_answer="x",
                       kind="single_fact") for n in docs]
    world = make_world(docs, qs, HashingEmbedder(), HashingEmbedder(salt="o"))
    s = build_scenario("stale_corpus", world, seed=0, params={"n_stale": 2})
    ev = s.evidence
    assert ev.index_manifest.built_with_config_hash == ev.baseline_manifest.built_with_config_hash
    assert ev.index_manifest.doc_ids == ev.baseline_manifest.doc_ids  # nothing is missing
    shrunk = [d for d in docs if ev.index_manifest.chunks_per_doc[d] < ev.baseline_manifest.chunks_per_doc[d]]
    assert len(shrunk) == 2 and all(ev.index_manifest.chunks_per_doc[d] == 1 for d in shrunk)
    assert truth_label(s.label.fault_type) == "stale_index" and "older corpus snapshot" in s.label.root_cause
