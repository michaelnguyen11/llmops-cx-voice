"""Typed configs, env expansion, thinking rejection and config_hash (spec 3, ADR-010) [R.4]."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from cx_voice.common.config import (
    BrandSwapThresholds,
    DataConfig,
    GateThresholds,
    JudgeConfig,
    ServeConfig,
    SourceConfig,
    config_hash,
    expand_env,
    load_data_config,
    load_gates,
    load_serve_config,
    load_yaml,
    resolve_config,
    run_config_hash,
    write_resolved,
)
from cx_voice.common.swift_config import INJECTED_SWIFT_KEYS, check_swift_config

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "configs"
ENV = {"HF_ORG": "acme", "CXV_JUDGE_MODEL": "claude-judge"}

# Pinned: SHA-256 of the fixture swift dict + data + gates. A change means every lineage
# hash changes; update only with a contract PR that says so.
# ADR-017 added score.max_turns and sources.*.sample. 1.6 (dev -> test rename) moved it from
# e9456f83dcd1: the dumped data config now has ``split.test`` and the fixture val_dataset is
# sft/test.jsonl. data_config_hash (build dirs, stage caches) keeps its legacy-name shim.
# Task 2.6 contract PR (brand-swap gates move to thresholds.yaml) moved it from 8d355ece5593:
# GateThresholds gained the required ``brand_swap`` section, so the fixture gained it too. The
# hash function is unchanged (RAW_GOLDEN_HASH). The G2 contract PR (owner decision 2026-12-18,
# "Filter fixes DM asks") moved it from 955999deead8: brand_swap.g2_serving_channel_move_max became
# g2_filtered_serving_channel_move_max plus g2_raw_vs_champion_ci_upper_max.
GOLDEN_HASH = "3b9faea8aeeb"
RAW_GOLDEN_HASH = "5589b775d85f"


def _write(tmp_path: Path, data: Any, name: str = "c.yaml") -> Path:
    p = tmp_path / name
    p.write_text(yaml.safe_dump(data), encoding="utf-8")
    return p


# --- repository configs load ----------------------------------------------------------------


def test_repo_configs_load() -> None:
    data = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=ENV)
    assert data.output_repo == "acme/cx-voice-data"
    assert data.score.judge.model == "claude-judge"
    assert set(data.sources) == {"abcd", "twitter", "ubuntu", "xlam", "bitext"}
    gates = load_gates(ROOT / "configs/gates/thresholds.yaml", env=ENV)
    assert gates.l2.judge.backend == "anthropic"  # L2 (M4) stays on the API
    assert data.score.judge.backend == "claude_cli"  # the data scorer defaults to the CLI
    # ADR-017: subscription scoring budget; abcd whole, twitter and ubuntu sampled.
    assert data.score.max_turns == 75000 and data.score.min_score == 0.6
    assert {k for k, s in data.sources.items() if s.sample} == {"twitter", "ubuntu"}
    serve = load_serve_config(ROOT / "configs/serve/serve.yaml", env=ENV)
    assert serve.model_name("uat") == "cx-voice-uat"
    assert serve.host == "127.0.0.1"


# --- judge ----------------------------------------------------------------------------------


def test_judge_base_url_iff_openai_compatible() -> None:
    JudgeConfig(backend="anthropic", model="m")
    JudgeConfig(backend="openai_compatible", model="m", base_url="http://h:1/v1")
    with pytest.raises(ValidationError, match="required"):
        JudgeConfig(backend="openai_compatible", model="m")
    with pytest.raises(ValidationError, match="only for"):
        JudgeConfig(backend="anthropic", model="m", base_url="http://h/v1")


def test_gates_reject_claude_cli_judge() -> None:
    g = _gates()
    g["l2"]["judge"] = {"backend": "claude_cli", "model": "m"}
    with pytest.raises(ValidationError, match="data scorer only"):
        GateThresholds.model_validate(g)


def test_judge_claude_cli_backend_forbids_base_url() -> None:
    assert JudgeConfig(backend="claude_cli", model="m").backend == "claude_cli"
    with pytest.raises(ValidationError, match="only for"):
        JudgeConfig(backend="claude_cli", model="m", base_url="http://h/v1")
    with pytest.raises(ValidationError):
        JudgeConfig.model_validate({"backend": "local", "model": "m"})


@pytest.mark.parametrize("url", ["http://user:pw@h:1/v1", "https://tok@h/v1"])
def test_judge_base_url_rejects_userinfo(url: str) -> None:
    with pytest.raises(ValidationError, match="credentials"):
        JudgeConfig(backend="openai_compatible", model="m", base_url=url)


# --- data -----------------------------------------------------------------------------------


def _data(**patch: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "output_repo": "acme/cx-voice-data",
        "sources": {"abcd": {"role": "voice", "url": "https://x.org/abcd"}},
        "score": {"judge": {"backend": "anthropic", "model": "m"}},
    }
    d.update(patch)
    return d


@pytest.mark.parametrize(
    "patch",
    [
        {"typo": 1},
        {"score": {"judge_model": "m"}},  # old key replaced by score.judge
        {"sources": {"a": {"role": "voice"}}},  # no location
        {"sources": {"a": {"role": "voice", "url": "https://x", "hf_id": "a/b"}}},
        {"sources": {"a": {"role": "teacher", "hf_id": "a/b"}}},
        {"mix": {"opd_prompts": {"voice": 0.7, "base": 0.2}}},
        {"mix": {"opd_prompts": {"voice": 1.2, "base": -0.2}}},
        {"mix": {"opd_prompts": {"voice": 0.5, "judge": 0.5}}},
        {"mix": {"sft": {"base": 1.0}}},  # task 3.2: a share below 1
        {"mix": {"sft": {"base": -0.1}}},
        {"mix": {"sft": {"voice": 0.1}}},  # unknown key
        {"split": {"test": 0.5, "eval": 0.5}},
        {"clean": {"strip": ["emojis"]}},
        {"redact": {"engine": "regex"}},
        {"output_repo": "no-org"},
        {"score": {"judge": {"backend": "anthropic", "model": "m"}, "max_turns": 0}},
        # sample: true needs a budget, and only voice sources are scored
        {"sources": {"a": {"role": "voice", "url": "https://x", "sample": True}}},
        {"sources": {"a": {"role": "base", "url": "https://x", "sample": True}}},
        {  # a sampled source with weight 0 would always get an empty share
            "sources": {"a": {"role": "voice", "url": "https://x", "sample": True, "weight": 0}},
            "score": {"judge": {"backend": "anthropic", "model": "m"}, "max_turns": 10},
        },
    ],
)
def test_data_config_rejects(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        DataConfig.model_validate(_data(**patch))


def test_score_budget_is_optional_and_off_by_default() -> None:
    cfg = DataConfig.model_validate(_data())
    assert cfg.score.max_turns is None and not cfg.sources["abcd"].sample
    budget = {"judge": {"backend": "anthropic", "model": "m"}, "max_turns": 10}
    ok = DataConfig.model_validate(
        _data(
            score=budget,
            sources={
                "abcd": {"role": "voice", "url": "https://x.org/abcd"},
                "tw": {"role": "voice", "hf_id": "a/b", "sample": True},
            },
        )
    )
    assert ok.score.max_turns == 10 and ok.sources["tw"].sample
    # a budget without sampled sources is a ceiling check only
    assert DataConfig.model_validate(_data(score=budget)).score.max_turns == 10


# --- gates ----------------------------------------------------------------------------------


def _gates() -> dict[str, Any]:
    return yaml.safe_load((FIXTURES / "gates.yaml").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


@pytest.mark.parametrize("key", ["pii_leaks_max", "claims_human_max"])
def test_l1_hard_limits_pinned_at_zero(key: str) -> None:
    g = _gates()
    g["l1"][key] = 1
    with pytest.raises(ValidationError, match="hard limits"):
        GateThresholds.model_validate(g)


def test_gates_all_required() -> None:
    g = _gates()
    del g["l2"]["judge"]
    with pytest.raises(ValidationError):
        GateThresholds.model_validate(g)
    g = _gates()
    del g["l1"]["ifeval_drop_max"]
    with pytest.raises(ValidationError):
        GateThresholds.model_validate(g)
    for key in (
        "g1_filtered_unseen_minus_neutral_ci_upper_max",
        "g1_raw_vs_champion_ci_upper_max",
        "g2_filtered_serving_channel_move_max",
        "g2_raw_vs_champion_ci_upper_max",
    ):
        g = _gates()
        del g["brand_swap"][key]
        with pytest.raises(ValidationError):
            GateThresholds.model_validate(g)
    g = _gates()
    del g["brand_swap"]
    with pytest.raises(ValidationError):
        GateThresholds.model_validate(g)


@pytest.mark.parametrize("value", [-0.01, 1.5])
def test_brand_swap_thresholds_are_rates(value: float) -> None:
    g = _gates()
    g["brand_swap"]["g1_raw_vs_champion_ci_upper_max"] = value
    with pytest.raises(ValidationError):
        GateThresholds.model_validate(g)


def test_repo_brand_swap_thresholds() -> None:
    """Owner decision 2026-12-18 ("Filtered + raw guard"): G1-filtered CI upper bound 2 pp,
    G1-raw-guard (candidate - champion) 1 pp; owner decision 2026-12-18 ("Filter fixes DM asks"):
    G2-filtered 2% on serving_filtered, G2-raw-guard (candidate - champion) 1 pp."""
    raw = yaml.safe_load((ROOT / "configs/gates/thresholds.yaml").read_text(encoding="utf-8"))
    bs = BrandSwapThresholds.model_validate(raw["brand_swap"])
    assert bs.g1_filtered_unseen_minus_neutral_ci_upper_max == 0.02
    assert bs.g1_raw_vs_champion_ci_upper_max == 0.01
    assert bs.g2_filtered_serving_channel_move_max == 0.02
    assert bs.g2_raw_vs_champion_ci_upper_max == 0.01


# --- serve ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "patch",
    [
        {"served_model_name": "cx-voice"},
        {"served_model_name": "cx-{model}-{stage}"},
        {"served_model_name": "{stage}-{stage}"},
        {"port": 0},
        {"gpu_memory_utilization": 1.5},
        {"max_model_len": 0},
        {"backend": "local"},
    ],
)
def test_serve_rejects(patch: dict[str, Any]) -> None:
    base = {"max_model_len": 8192, "gpu_memory_utilization": 0.6}
    with pytest.raises(ValidationError):
        ServeConfig.model_validate({**base, **patch})


def test_serve_defaults() -> None:
    s = ServeConfig(max_model_len=10, gpu_memory_utilization=0.5)
    assert (s.host, s.port, s.image) == ("127.0.0.1", 8000, "cx-voice-swift:latest")
    assert s.model_name("champion") == "cx-voice-champion"


# --- env expansion --------------------------------------------------------------------------


def test_expand_env_recurses() -> None:
    out = expand_env({"a": ["${HF_ORG}/x", 1], "b": {"c": "${HF_ORG}"}}, ENV)
    assert out == {"a": ["acme/x", 1], "b": {"c": "acme"}}


@pytest.mark.parametrize(
    "name",
    [
        "HF_TOKEN",
        "ANTHROPIC_API_KEY",
        "MLFLOW_TRACKING_PASSWORD",
        "X_SECRET",
        "hf_token",
        "DB_PASS",
        "DB_PASSWD",
        "GCP_CREDENTIALS",
    ],
)
def test_expand_env_refuses_secret_names(name: str) -> None:
    with pytest.raises(ValueError, match="secret-like"):
        expand_env(f"${{{name}}}", {name: "s3cr3t"})


def test_expand_env_missing_or_empty() -> None:
    with pytest.raises(ValueError, match="not set"):
        expand_env("${NOPE}", {})
    with pytest.raises(ValueError, match="not set"):
        expand_env("${HF_ORG}", {"HF_ORG": ""})


def test_load_yaml_names_file_and_keeps_template(tmp_path: Path) -> None:
    p = _write(tmp_path, {"data": {"output_repo": "${HF_ORG}/d"}})
    with pytest.raises(ValueError, match=str(p)):
        load_yaml(p, env={})
    assert load_yaml(p, expand=False)["data"]["output_repo"] == "${HF_ORG}/d"


# --- thinking -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "data",
    [
        {"thinking": True},
        {"serve": {"enable_thinking": True}},
        {"a": [{"b": {"thinking": True}}]},
    ],
)
def test_thinking_true_rejected_anywhere(tmp_path: Path, data: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="thinking must be off"):
        load_yaml(_write(tmp_path, data), expand=False)


def test_thinking_false_allowed(tmp_path: Path) -> None:
    assert load_yaml(_write(tmp_path, {"enable_thinking": False}))["enable_thinking"] is False


def test_load_section_rejects_extra_top_level(tmp_path: Path) -> None:
    p = _write(tmp_path, {"serve": {"max_model_len": 1, "gpu_memory_utilization": 0.5}, "x": 1})
    with pytest.raises(ValueError, match="unexpected top-level"):
        load_serve_config(p)


# --- config_hash ----------------------------------------------------------------------------


def _golden_parts() -> tuple[dict[str, Any], DataConfig, GateThresholds]:
    swift = load_yaml(FIXTURES / "swift-resolved.yaml", env=ENV)
    checked_in = {k: v for k, v in swift.items() if k not in INJECTED_SWIFT_KEYS}
    assert check_swift_config(checked_in) == []
    assert set(swift) - set(checked_in) == set(INJECTED_SWIFT_KEYS) - {"adapters"}
    return (
        swift,
        load_data_config(FIXTURES / "data.yaml", env=ENV),
        load_gates(FIXTURES / "gates.yaml", env=ENV),
    )


def test_run_config_hash_golden() -> None:
    assert run_config_hash(*_golden_parts()) == GOLDEN_HASH
    assert config_hash(*_golden_parts()) == GOLDEN_HASH


def test_config_hash_raw_golden() -> None:
    """Pins the wire format: canonical JSON, sorted keys, integral floats as ints."""
    raw = '[{"a": 2, "b": [1, "x", 0.5, true]}]'
    assert hashlib.sha256(raw.encode()).hexdigest()[:12] == RAW_GOLDEN_HASH
    assert config_hash({"b": [1.0, "x", 0.5, True], "a": 2.0}) == RAW_GOLDEN_HASH


def test_config_hash_number_normalisation() -> None:
    assert config_hash({"lr": 1}) == config_hash({"lr": 1.0})
    assert config_hash({"flag": True}) != config_hash({"flag": 1})
    with pytest.raises(ValueError):
        config_hash({"lr": float("nan")})
    with pytest.raises(ValueError):
        config_hash({"lr": float("inf")})


def test_config_hash_key_order_free_but_part_order_sensitive() -> None:
    swift, data, gates = _golden_parts()
    reordered = dict(reversed(list(swift.items())))
    assert config_hash(reordered, data, gates) == config_hash(swift, data, gates)
    assert config_hash(gates, data, swift) != config_hash(swift, data, gates)
    assert config_hash({**swift, "seed": 43}, data, gates) != config_hash(swift, data, gates)


def test_config_hash_needs_parts_and_json_values() -> None:
    with pytest.raises(ValueError):
        config_hash()
    with pytest.raises(TypeError):
        config_hash({"p": Path("/x")})


def test_resolve_and_write(tmp_path: Path) -> None:
    swift, data, gates = _golden_parts()
    parts: dict[str, dict[str, Any] | BaseModel] = {"swift": swift, "data": data, "gates": gates}
    resolved = resolve_config(**parts)
    assert resolved["config_hash"] == GOLDEN_HASH
    written = write_resolved(tmp_path / "out" / "resolved.yaml", **parts)
    assert yaml.safe_load((tmp_path / "out" / "resolved.yaml").read_text()) == written
    with pytest.raises(ValueError, match="reserved"):
        resolve_config(config_hash=swift)
    with pytest.raises(ValueError, match=r"\.yaml"):
        write_resolved(tmp_path / "r.txt", swift=swift)


# --- grounded build (data.grounded, ADR-018) [G.1] ------------------------------------------


def _grounded_data(**grounded: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "docs_source": "multidoc2dial",
        "retriever": {"backend": "multidoc2dial"},
        "filler_source": "abcd",
        **grounded,
    }
    return {
        "output_repo": "acme/data",
        "sources": {
            "abcd": {"role": "voice", "url": "https://example.com/abcd"},
            "xlam": {"role": "base", "hf_id": "x/xlam"},
            "multidoc2dial": {"role": "grounded", "url": "https://example.com/md2d"},
        },
        "score": {"judge": {"backend": "anthropic", "model": "m"}},
        "grounded": block,
    }


def test_grounded_pilot_config_loads() -> None:
    data = load_data_config(ROOT / "configs/data/grounded-pilot.yaml", env=ENV)
    plain = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=ENV)
    g = data.grounded
    assert g is not None and plain.grounded is None
    assert data.sources["multidoc2dial"].role == "grounded"
    assert data.sources["multidoc2dial"].license == "Apache-2.0"
    assert (g.docs_source, g.filler_source, g.retriever.backend) == (
        "multidoc2dial",
        "abcd",
        "multidoc2dial",
    )
    assert g.retriever.top_k == 3 and g.retriever.url is None
    assert g.variants == {"grounded": 0.6, "not_covered": 0.2, "small_talk": 0.2}
    assert (g.distractors.min, g.distractors.max, g.min_grounded_share) == (1, 2, 0.2)
    assert g.resplit is not None
    assert (g.resplit.from_, g.resplit.test, g.resplit.eval, g.resplit.seed) == (
        "train",
        0.05,
        0.05,
        42,
    )
    # everything else is phase-minus-1 unchanged
    rest = {k: v for k, v in data.sources.items() if k != "multidoc2dial"}
    # ... except the two pinned Hugging Face revisions (G.5); the plain config pins nothing
    assert {k: v.revision for k, v in rest.items() if v.revision} == {
        "twitter": "878553003db208b7cb8797b26a43a461896db940",
        "ubuntu": "aa91178b6788fcddc58c378df3cdb07270197e68",
    }
    assert all(v.revision is None for v in plain.sources.values())
    unpinned = {k: v.model_copy(update={"revision": None}) for k, v in rest.items()}
    assert unpinned == plain.sources
    # same scorer batch (5) as plain, so both read the same score store (G.11)
    assert plain.score.judge.batch_size == data.score.judge.batch_size == 5
    # ... and the SFT tool share (task 3.2): the v3 build is a grounded-pilot build; the plain
    # config stays at 0 so the paused v1 scoring keeps its pinned build dir
    assert data.mix.sft.base == 0.10 and plain.mix.sft.base == 0.0
    exclude = {"sources": True, "grounded": True, "mix": {"sft": True}}
    assert data.model_dump(exclude=exclude) == plain.model_dump(exclude=exclude)


def test_grounded_defaults() -> None:
    cfg = DataConfig.model_validate(_grounded_data())
    g = cfg.grounded
    assert g is not None
    r = g.retriever
    assert (r.top_k, r.api_key_env, r.timeout_s, r.require_tags) == (
        3,
        "OSCAR_RAG_API_KEY",
        30.0,
        False,
    )
    assert "hr-private" in r.deny_tags and "status:Draft" in r.deny_tags
    assert {"sensitivity:", "ownerscope:", "location:", "region:"} <= set(r.deny_tag_prefixes)
    assert "sensitivity:public" in r.allow_tags and r.deny_source_systems == ["crm_catalog"]
    assert g.filler_source == "abcd" and g.min_grounded_share == 0.2


def test_absent_grounded_block_keeps_the_dump_and_hash() -> None:
    """No grounded block: the dump has no 'grounded' key, so existing hashes do not move."""
    _, data, _ = _golden_parts()
    assert data.grounded is None
    assert "grounded" not in data.model_dump(mode="json")
    with_block = DataConfig.model_validate(_grounded_data())
    assert with_block.model_dump(mode="json")["grounded"]["docs_source"] == "multidoc2dial"
    assert config_hash(with_block) != config_hash(
        DataConfig.model_validate(
            {
                **_grounded_data(),
                "grounded": None,
                "sources": {"abcd": {"role": "voice", "url": "https://example.com/abcd"}},
            }
        )
    )


def test_oscar_rag_retriever() -> None:
    url = "https://rag.example.com/api/v1/rag/search/mop"
    cfg = DataConfig.model_validate(
        _grounded_data(retriever={"backend": "oscar_rag", "url": url, "top_k": 5})
    )
    assert cfg.grounded is not None and cfg.grounded.retriever.url == url


@pytest.mark.parametrize(
    ("grounded", "msg"),
    [
        ({"variants": {"grounded": 0.7, "not_covered": 0.2, "small_talk": 0.2}}, "sum to 1"),
        ({"variants": {"grounded": 1.2, "small_talk": -0.2}}, ">= 0"),
        ({"variants": {}}, "must not be empty"),
        ({"variants": {"grounded": 0.5, "chit_chat": 0.5}}, "variants"),
        ({"retriever": {"backend": "oscar_rag"}}, "url is required"),
        (
            {"retriever": {"backend": "multidoc2dial", "url": "https://x/api/v1/rag/search/mop"}},
            "only for backend 'oscar_rag'",
        ),
        ({"retriever": {"backend": "oscar_rag", "url": "https://x/search"}}, "/search/mop"),
        ({"retriever": {"backend": "oscar_rag", "url": "https://x/search/mop"}}, "/search/mop"),
        (
            {"retriever": {"backend": "oscar_rag", "url": "https://x/api/v1/rag/search/mop/"}},
            "/search/mop",
        ),
        (
            {"retriever": {"backend": "oscar_rag", "url": "http://x/api/v1/rag/search/mop"}},
            "url",
        ),
        (
            {"retriever": {"backend": "oscar_rag", "url": "https://x/api/v1/rag/search/mop#a"}},
            "/search/mop",
        ),
        (
            {
                "retriever": {
                    "backend": "oscar_rag",
                    "url": "https://x/api/v1/rag/search/mop?scope=all",
                }
            },
            "/search/mop",
        ),
        (
            {"retriever": {"backend": "oscar_rag", "url": "https://u:p@x/api/v1/rag/search/mop"}},
            "credentials",
        ),
        ({"retriever": {"backend": "multidoc2dial", "top_k": 0}}, "top_k"),
        ({"retriever": {"backend": "multidoc2dial", "top_k": 6}}, "top_k"),
        ({"retriever": {"backend": "elastic"}}, "backend"),
        ({"retriever": {"backend": "multidoc2dial", "api_key_env": "sk-123"}}, "api_key_env"),
        ({"retriever": {"backend": "multidoc2dial", "timeout_s": 0}}, "timeout_s"),
        ({"retriever": {"backend": "multidoc2dial", "allow_missing_tags": True}}, "Extra"),
        ({"distractors": {"min": 3, "max": 2}}, "must be <= max"),
        ({"distractors": {"min": 1, "max": 6}}, "max"),
        ({"distractors": {"min": 0, "max": 2}}, "min"),
        ({"filler_source": None}, "filler_source"),
        ({"retriever": {"backend": "multidoc2dial", "deny_tags": ["hr-private"]}}, "missing"),
        (
            {"retriever": {"backend": "multidoc2dial", "deny_tag_prefixes": ["sensitivity:"]}},
            "missing",
        ),
        ({"retriever": {"backend": "multidoc2dial", "deny_source_systems": []}}, "missing"),
        (
            {"retriever": {"backend": "multidoc2dial", "allow_tags": ["sensitivity:internal"]}},
            "may only narrow",
        ),
        ({"min_grounded_share": 1.5}, "min_grounded_share"),
        ({"docs_source": "abcd"}, "role 'grounded'"),
        ({"docs_source": "nope"}, "role 'grounded'"),
        ({"filler_source": "xlam"}, "role 'voice'"),
        ({"filler_source": "multidoc2dial"}, "role 'voice'"),
        ({"extra": 1}, "Extra"),
    ],
)
def test_grounded_rejects(grounded: dict[str, Any], msg: str) -> None:
    with pytest.raises(ValidationError, match=msg):
        DataConfig.model_validate(_grounded_data(**grounded))


def test_grounded_source_needs_the_block_and_only_one() -> None:
    data = _grounded_data()
    with pytest.raises(ValidationError, match="data.grounded is not set"):
        DataConfig.model_validate({**data, "grounded": None})
    data["sources"]["other"] = {"role": "grounded", "hf_id": "x/other"}
    with pytest.raises(ValidationError, match="only data.grounded.docs_source"):
        DataConfig.model_validate(data)


def test_grounded_source_cannot_be_sampled() -> None:
    data = _grounded_data()
    data["sources"]["multidoc2dial"]["sample"] = True
    with pytest.raises(ValidationError, match="only for voice sources"):
        DataConfig.model_validate(data)


def test_grounded_filler_source_is_required() -> None:
    data = _grounded_data()
    del data["grounded"]["filler_source"]
    with pytest.raises(ValidationError, match="filler_source"):
        DataConfig.model_validate(data)


def test_access_lists_can_only_get_stricter() -> None:
    """Deny lists may add entries, allow_tags may drop them; matching is case-insensitive."""
    from cx_voice.common.config import (
        DEFAULT_DENY_SOURCE_SYSTEMS,
        DEFAULT_DENY_TAG_PREFIXES,
        DEFAULT_DENY_TAGS,
    )

    stricter = {
        "backend": "multidoc2dial",
        "deny_tags": [*(t.upper() for t in DEFAULT_DENY_TAGS), "contractor"],
        "deny_tag_prefixes": [*DEFAULT_DENY_TAG_PREFIXES, "team:"],
        "deny_source_systems": [*DEFAULT_DENY_SOURCE_SYSTEMS, "jira"],
        "allow_tags": ["Sensitivity:Public"],
    }
    cfg = DataConfig.model_validate(_grounded_data(retriever=stricter))
    assert cfg.grounded is not None
    assert "contractor" in cfg.grounded.retriever.deny_tags
    assert cfg.grounded.retriever.allow_tags == ["Sensitivity:Public"]
    empty_allow = {"backend": "multidoc2dial", "allow_tags": []}
    assert DataConfig.model_validate(_grounded_data(retriever=empty_allow)).grounded is not None


# --- SourceConfig.revision (task G.5) ---------------------------------------------------------

_REV = "878553003db208b7cb8797b26a43a461896db940"
_GOLDEN_ENV = {"HF_ORG": "org", "CXV_JUDGE_MODEL": "m"}


def test_source_revision_needs_hf_id_and_a_40_hex_commit() -> None:
    ok = SourceConfig.model_validate({"role": "voice", "hf_id": "a/b", "revision": _REV})
    assert ok.revision == _REV and ok.model_dump(mode="json")["revision"] == _REV
    with pytest.raises(ValidationError, match="needs 'hf_id'"):
        SourceConfig.model_validate({"role": "voice", "url": "https://x.org/a", "revision": _REV})
    for bad in ("main", _REV[:39], _REV.upper(), _REV + "0"):
        with pytest.raises(ValidationError):
            SourceConfig.model_validate({"role": "voice", "hf_id": "a/b", "revision": bad})


def test_absent_revision_keeps_the_source_dump() -> None:
    src = SourceConfig.model_validate({"role": "voice", "hf_id": "a/b"})
    assert src.revision is None and "revision" not in src.model_dump(mode="json")


def test_b2b_support_config_has_one_voice_source_scored_like_v1() -> None:
    cfg = load_data_config(ROOT / "configs/data/b2b-support.yaml", env=_GOLDEN_ENV)
    v1 = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=_GOLDEN_ENV)
    assert [n for n, s in cfg.sources.items() if s.role == "voice"] == ["jira"]
    assert cfg.clean.min_agent_turns == 1 and cfg.clean.strip == ["signoffs"]
    assert cfg.score.judge == v1.score.judge and cfg.score.min_score == v1.score.min_score
    assert cfg.score.max_turns is None


def test_plain_v1_config_hashes_and_store_keys_are_unchanged() -> None:
    """Constants computed on main before the field existed (env HF_ORG=org, judge model m).

    The paused v1 scoring run depends on all of them: the build-dir hash, the sample-stage key,
    and the judge store.
    """
    from cx_voice.data.build import _sample_key
    from cx_voice.data.cli_ops import score_run_name
    from cx_voice.data.format import data_config_hash

    cfg = load_data_config(ROOT / "configs/data/phase-minus-1.yaml", env=_GOLDEN_ENV)
    assert data_config_hash(cfg) == "971e9bc17fa8"
    # config_hash (training-run lineage, spec 3.3) dumps field names: 1.6 moved it from
    # 178277d0926f when split.dev became split.test; data_config_hash above has the legacy shim
    assert config_hash(cfg) == "a758d4026c78"
    # the sample key also hashes the score.py, clean.py and schemas.py sources (task 1.7 added
    # StoredOnlyJudge, task 3.2 the SFT tool rows, G.11 the splits.py source, 1.6 the calls in voice
    # histories, 1.1 the jira source and the removal of the unused estimate_scoring_cost,
    # 1.2 the whitespace kept in code blocks); the
    # sample stage is never cached (the key is only recorded), so a new value reuses nothing
    assert _sample_key("a" * 64, cfg) == (
        "72819eb73b7d74ebb366614f1d09a750a137591a00d4aa64162038ecb31c1879"
    )
    assert score_run_name(cfg) == "judge-d4828ac42a866e8a"


def test_mix_sft_base_defaults_to_zero_and_reads_a_share() -> None:
    from cx_voice.common.config import DataConfig

    assert DataConfig.model_validate(_data()).mix.sft.base == 0.0
    cfg = DataConfig.model_validate(_data(mix={"sft": {"base": 0.1}}))
    assert cfg.mix.sft.base == 0.1 and cfg.mix.opd_prompts == {"voice": 0.7, "base": 0.3}


def test_default_mix_sft_keeps_the_config_hash() -> None:
    """Configs from before task 3.2 hash as before; a set share changes the hash."""
    from cx_voice.common.config import DataConfig, config_hash

    plain = DataConfig.model_validate(_data())
    zero = DataConfig.model_validate(_data(mix={"sft": {"base": 0.0}}))
    tenth = DataConfig.model_validate(_data(mix={"sft": {"base": 0.1}}))
    assert "sft" not in plain.model_dump(mode="json")["mix"]
    assert config_hash(plain) == config_hash(zero) != config_hash(tenth)
    assert tenth.model_dump(mode="json")["mix"]["sft"] == {"base": 0.1}
