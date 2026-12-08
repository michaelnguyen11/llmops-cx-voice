import logging
from pathlib import Path

import pytest

from cx_voice.common.env import Settings, SettingsError, default_env_file, load_settings

TOKEN = "hf_FAKE_TOKEN_do_not_leak"
KEY = "mlflow_FAKE_PASSWORD_do_not_leak"
BASE = {
    "HF_TOKEN": TOKEN,
    "HF_ORG": "acme",
    "MLFLOW_TRACKING_URI": "http://gb10:5000",
    "MLFLOW_TRACKING_USERNAME": "svc",
    "MLFLOW_TRACKING_PASSWORD": KEY,
}


def test_loads_from_environ_with_defaults() -> None:
    s = load_settings(environ=dict(BASE))
    assert s.hf_org == "acme"
    assert s.mlflow_experiment_name == "cx-voice"
    assert s.cxv_mem_floor_gb == 18.0
    assert s.hf_token.get_secret_value() == TOKEN


def test_env_file_fallback_and_environ_wins(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text(
        "# comment\nHF_TOKEN=from_file\nHF_ORG='file-org'\nexport MLFLOW_TRACKING_USERNAME=u\n"
        "MLFLOW_TRACKING_URI=http://h:5000\nCXV_MEM_FLOOR_GB=20\nCXV_CACHE_DIR=/tmp/x\n"
    )
    f.chmod(0o600)
    s = load_settings(env_file=f, environ={"HF_ORG": "env-org"})
    assert s.hf_org == "env-org"
    assert s.hf_token.get_secret_value() == "from_file"
    assert s.cxv_mem_floor_gb == 20.0
    assert s.cxv_cache_dir == Path("/tmp/x")


def test_env_file_var_and_missing_explicit_file(tmp_path: Path) -> None:
    with pytest.raises(SettingsError, match="env file not found"):
        load_settings(environ={"CXV_ENV_FILE": str(tmp_path / "nope")})


def test_missing_variable_named_without_values() -> None:
    env = {"HF_TOKEN": TOKEN, "HF_ORG": "acme"}
    with pytest.raises(SettingsError) as exc:
        load_settings(environ=env)
    msg = str(exc.value)
    assert "MLFLOW_TRACKING_URI" in msg
    assert TOKEN not in msg and "acme" not in msg


def test_invalid_number_error_hides_value() -> None:
    with pytest.raises(SettingsError) as exc:
        load_settings(environ={**BASE, "CXV_MEM_FLOOR_GB": "secret-ish"})
    assert "CXV_MEM_FLOOR_GB" in str(exc.value)
    assert "secret-ish" not in str(exc.value)


def test_tokens_never_appear_in_repr_str_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    s = load_settings(environ=dict(BASE))
    with caplog.at_level(logging.DEBUG):
        logging.getLogger("t").info("settings: %s %r", s, s)
    outputs = [repr(s), str(s), s.model_dump_json(), str(s.model_dump()), caplog.text]
    for out in outputs:
        assert TOKEN not in out
        assert KEY not in out


def test_open_permissions_refused_without_values(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("\n".join(f"{k}={v}" for k, v in BASE.items()))
    f.chmod(0o644)
    with pytest.raises(SettingsError) as exc:
        load_settings(env_file=f, environ={})
    assert f"chmod 600 {f}" in str(exc.value)
    assert TOKEN not in str(exc.value)
    f.chmod(0o600)
    assert isinstance(load_settings(env_file=f, environ={}), Settings)


def test_pseudonym_salt_is_secret_and_optional() -> None:
    assert load_settings(environ=dict(BASE)).cxv_pseudonym_salt is None
    s = load_settings(environ={**BASE, "CXV_PSEUDONYM_SALT": "pepper"})
    assert s.cxv_pseudonym_salt is not None
    assert s.cxv_pseudonym_salt.get_secret_value() == "pepper"
    assert "pepper" not in repr(s)


def test_default_env_file_walks_up_to_pyproject(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert default_env_file(sub) == tmp_path.resolve() / ".env"
    assert default_env_file(tmp_path) == tmp_path.resolve() / ".env"


def test_default_env_file_fallback_without_pyproject(tmp_path: Path) -> None:
    found = default_env_file(tmp_path)
    assert found.name == ".env"


def test_default_file_is_used_from_repo_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    env = tmp_path / ".env"
    env.write_text("\n".join(f"{k}={v}" for k, v in BASE.items()))
    env.chmod(0o600)
    sub = tmp_path / "src"
    sub.mkdir()
    monkeypatch.chdir(sub)
    assert load_settings(environ={}).hf_org == "acme"


def test_dotenv_is_gitignored() -> None:
    root = Path(__file__).resolve().parents[2]
    lines = (root / ".gitignore").read_text().splitlines()
    assert ".env" in [line.strip() for line in lines]


def test_mlflow_defaults_and_secret_types() -> None:
    s = load_settings(environ=dict(BASE))
    assert s.mlflow_tracking_uri == "http://gb10:5000"
    assert s.mlflow_tracking_password is not None
    assert s.mlflow_tracking_password.get_secret_value() == KEY
    assert s.cxv_cache_dir == Path("~/.cache/cx-voice").expanduser()


def test_credentials_optional_and_tilde_cache_dir() -> None:
    env = {"HF_TOKEN": "t", "HF_ORG": "o", "MLFLOW_TRACKING_URI": "file:///x"}
    s = load_settings(environ={**env, "CXV_CACHE_DIR": "~/c"})
    assert s.mlflow_tracking_username is None and s.mlflow_tracking_password is None
    assert s.cxv_cache_dir == Path("~/c").expanduser()
