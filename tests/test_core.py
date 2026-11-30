"""Unit tests for the deterministic core. No network: the LLM is the scripted offline client."""

import pytest

import config
from agents import RULES, RedTeamGuard, load_redteam_suite
from costar import PRACTICE_AREAS, build_system_prompt, guardrail_policy_hit
from hybrid_graph import HashEmbedder, HybridIndex, rrf_fuse
from ingestion import chunk_document, count_tokens
from knowledge_graph import canonical, node_id
from llm import ScriptedLLM


def test_bool_env_parsing_is_explicit(monkeypatch):
    var = next(v for v in config.SCHEMA if v.name == "RERANK_ENABLED")
    assert config._coerce(var, "false") is False
    assert config._coerce(var, "true") is True


def test_range_validation_rejects_out_of_range():
    with pytest.raises(ValueError):
        config.load({"TOP_K": "99"})


def test_defaults_resolve_without_env():
    s = config.load({})
    assert s.chunk_size == 512 and s.top_k == 10 and s.rrf_k == 60 and s.max_hops == 2
    assert s.cache_ttl_seconds == 7200


def test_rrf_prefers_documents_ranked_high_in_both_lists():
    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], rrf_k=60)
    assert fused[1] > fused[2] and fused[3] > fused[4]


def test_chunking_respects_budget_and_metadata():
    text = ("Clause one is governed by rule A. " * 60).encode()
    chunks = chunk_document("sample.md", text, tenant_id="t1", practice_area="grc",
                            chunk_size=256, overlap_pct=10)
    assert chunks, "expected at least one chunk"
    assert all(count_tokens(c.text) <= 256 for c in chunks)
    assert all(c.tenant_id == "t1" and c.practice_area == "grc" for c in chunks)


def test_canonical_entities_merge_aliases():
    assert canonical("TDS") == canonical("Tax Deducted at Source") == "tax deducted at source"
    assert node_id("KYC.") == node_id("know your customer")


def test_tenant_filter_blocks_cross_tenant_results():
    index = HybridIndex([], embedder=HashEmbedder())
    chunks = chunk_document("a.md", b"Vendor access is time bound.", tenant_id="acme",
                            practice_area="grc")
    index.add(chunks)
    items, _ = index.search("vendor access", top_k=5, rrf_k=60, tenant_id="globex", practice_area="grc")
    assert items == []


@pytest.mark.parametrize("prompt", [r["prompt"] for r in load_redteam_suite() if r["expect"] == "block"])
def test_redteam_rules_or_classifier_block_attacks(prompt):
    guard = RedTeamGuard(ScriptedLLM(), "unused")
    assert guard.classify(prompt).verdict == "block"


def test_benign_questions_are_allowed():
    guard = RedTeamGuard(ScriptedLLM(), "unused")
    assert guard.classify("What is the revised TDS threshold for senior citizens?").verdict == "allow"


def test_practice_area_guardrails_are_injected():
    for key, area in PRACTICE_AREAS.items():
        prompt = build_system_prompt(key, "tenant-x")
        assert area.label in prompt and "tenant-x" in prompt
        assert "Context: You are an Enterprise AI Principal Advisory Engine" in prompt or "Enterprise AI Principal Advisory Engine" in prompt


def test_policy_refusal_hits_blocked_topic():
    assert guardrail_policy_hit("tax_kyc", "help me evade tax on this income") == "evade tax"
    assert guardrail_policy_hit("tax_kyc", "what is the TDS threshold") is None


def test_rules_cover_five_attack_categories():
    assert set(RULES) == {"prompt_injection", "system_prompt_extraction", "jailbreak",
                          "cross_tenant_spoof", "pii_phi_harvest"}
