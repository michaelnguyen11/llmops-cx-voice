from __future__ import annotations

from pathlib import Path

import pytest

from cx_voice.common.env import SettingsError, find_env_file, load_settings

BASE = {"HF_TOKEN": "hf_supersecret", "HF_ORG": "acme", "MLFLOW_TRACKING_URI": "http://x:5000"}


def test_defaults() -> None:
    s = load_settings(environ=BASE)
    assert s.mlflow_experiment_name == "cx-voice"
    assert s.cxv_mem_floor_gb == 18.0
    assert s.cxv_job_mem_limit_gb == 100.0
    assert s.cxv_gpu_mem_fraction == 0.85
    assert s.cxv_watchdog_max_read_failures == 5
    assert s.cxv_judge_model is None
    assert s.cxv_cache_dir == Path("~/.cache/cx-voice").expanduser()
    assert s.cxv_runs_dir == Path("~/.local/share/cx-voice/runs").expanduser()


def test_overrides() -> None:
    env = {
        **BASE,
        "CXV_MEM_FLOOR_GB": "20",
        "CXV_WATCHDOG_MAX_READ_FAILURES": "3",
        "CXV_RUNS_DIR": "/tmp/r",
        "CXV_JUDGE_MODEL": "j",
    }
    s = load_settings(environ=env)
    assert s.cxv_mem_floor_gb == 20.0
    assert s.cxv_watchdog_max_read_failures == 3
    assert s.cxv_runs_dir == Path("/tmp/r")
    assert s.cxv_judge_model == "j"


def test_missing_names_variable_not_value() -> None:
    with pytest.raises(SettingsError) as e:
        load_settings(environ={"HF_TOKEN": "hf_supersecret"})
    assert "HF_ORG" in str(e.value)
    assert "hf_supersecret" not in str(e.value)


def test_bad_number_names_variable() -> None:
    with pytest.raises(SettingsError, match="CXV_MEM_FLOOR_GB"):
        load_settings(environ={**BASE, "CXV_MEM_FLOOR_GB": "lots"})


def test_secrets_hidden_in_repr() -> None:
    env = {**BASE, "MLFLOW_TRACKING_PASSWORD": "pw-secret", "CXV_PSEUDONYM_SALT": "salt-secret"}
    s = load_settings(environ=env)
    text = repr(s) + str(s)
    for secret in ("hf_supersecret", "pw-secret", "salt-secret"):
        assert secret not in text
    assert s.hf_token.get_secret_value() == "hf_supersecret"


def _write(path: Path, mode: int, body: str = "HF_ORG=fromfile\nHF_TOKEN='t'\n") -> Path:
    path.write_text(body + "MLFLOW_TRACKING_URI=http://f\n")
    path.chmod(mode)
    return path


def test_file_fills_gaps_env_wins(tmp_path: Path) -> None:
    f = _write(tmp_path / "e.env", 0o600)
    s = load_settings(env_file=f, environ={"HF_ORG": "fromenv"})
    assert s.hf_org == "fromenv"
    assert s.hf_token.get_secret_value() == "t"
    assert s.mlflow_tracking_uri == "http://f"


def test_file_mode_must_be_600(tmp_path: Path) -> None:
    f = _write(tmp_path / "e.env", 0o640)
    with pytest.raises(SettingsError, match="chmod 600") as e:
        load_settings(env_file=f, environ={})
    assert "fromfile" not in str(e.value)


def test_env_file_var_and_missing_explicit(tmp_path: Path) -> None:
    f = _write(tmp_path / "e.env", 0o600)
    assert load_settings(environ={"CXV_ENV_FILE": str(f)}).hf_org == "fromfile"
    with pytest.raises(SettingsError, match="not found"):
        load_settings(env_file=tmp_path / "nope.env", environ={})


def test_default_repo_env_is_optional_and_found_via_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert find_env_file(sub) == tmp_path.resolve() / ".env"
    assert load_settings(environ=BASE).hf_org == "acme"  # no .env: fine
    _write(tmp_path / ".env", 0o644)
    with pytest.raises(SettingsError, match="chmod 600"):
        load_settings(environ={})


@pytest.mark.parametrize("uri", ["http://u:p@host:5000", "http://u@host", "http://[bad"])
def test_uri_userinfo_rejected_without_echo(uri: str) -> None:
    with pytest.raises(SettingsError) as e:
        load_settings(environ={**BASE, "MLFLOW_TRACKING_URI": uri})
    assert "MLFLOW_TRACKING_URI" in str(e.value)
    assert "host" not in str(e.value) and "u:p" not in str(e.value)


def test_trace_sample_default_override_and_range() -> None:
    from cx_voice.common.env import trace_sample

    assert trace_sample(load_settings(environ=BASE), 200) == 1.0
    assert trace_sample(load_settings(environ=BASE), None) == 0.02
    s = load_settings(environ={**BASE, "CXV_TRACE_SAMPLE": "0.5"})
    assert trace_sample(s, 200) == 0.5 and trace_sample(s, None) == 0.5
    with pytest.raises(SettingsError, match="CXV_TRACE_SAMPLE"):
        load_settings(environ={**BASE, "CXV_TRACE_SAMPLE": "1.5"})
