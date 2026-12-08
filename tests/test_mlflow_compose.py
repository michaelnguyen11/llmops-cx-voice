"""Static checks on deploy/mlflow/compose.yaml (task 0.7, ADR-009). No Docker needed."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ROOT / "deploy" / "mlflow" / "compose.yaml"
VAR_REF = re.compile(r"^\$\{[A-Z][A-Z0-9_]*(:?[-?+].*)?\}$")
SECRET_WORDS = ("PASSWORD", "SECRET", "TOKEN", "KEY")


@pytest.fixture(scope="module")
def compose() -> dict[str, Any]:
    data = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def services(compose: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = compose["services"]
    return result


def test_project_name_and_services(compose: dict[str, Any]) -> None:
    assert compose["name"] == "cx-voice-mlflow"
    assert set(services(compose)) == {"postgres", "mlflow", "backup"}


def test_mlflow_binds_localhost_only(compose: dict[str, Any]) -> None:
    ports = services(compose)["mlflow"]["ports"]
    assert ports
    for port in ports:
        assert isinstance(port, str) and port.startswith("127.0.0.1:"), port


def test_only_mlflow_publishes_ports(compose: dict[str, Any]) -> None:
    for name, svc in services(compose).items():
        if name != "mlflow":
            assert "ports" not in svc, name


def test_postgres_has_no_ports_and_internal_network(compose: dict[str, Any]) -> None:
    pg = services(compose)["postgres"]
    assert "ports" not in pg
    assert pg["networks"] == ["backend"]
    assert compose["networks"]["backend"]["internal"] is True


def test_every_service_has_memory_limit(compose: dict[str, Any]) -> None:
    for name, svc in services(compose).items():
        assert re.fullmatch(r"\d+[mg]", str(svc.get("mem_limit", ""))), name


def test_no_gpu_requested(compose: dict[str, Any]) -> None:
    for name, svc in services(compose).items():
        assert "gpus" not in svc, name
        assert "runtime" not in svc, name
        assert "nvidia" not in yaml.safe_dump(svc).lower(), name
        devices = svc.get("deploy", {}).get("resources", {}).get("reservations", {})
        assert "devices" not in devices, name
    assert services(compose)["mlflow"]["environment"]["CUDA_VISIBLE_DEVICES"] == ""


def test_secrets_are_variable_references_only(compose: dict[str, Any]) -> None:
    checked = 0
    for name, svc in services(compose).items():
        env = svc.get("environment", {})
        assert isinstance(env, dict), name
        for key, value in env.items():
            if any(word in key.upper() for word in SECRET_WORDS):
                checked += 1
                assert VAR_REF.match(str(value)), f"{name}.{key} must be a ${{VAR}} reference"
    assert checked >= 5


def test_admin_and_db_passwords_are_required(compose: dict[str, Any]) -> None:
    env = services(compose)["mlflow"]["environment"]
    for key in (
        "POSTGRES_PASSWORD",
        "MLFLOW_AUTH_ADMIN_PASSWORD",
        "MLFLOW_FLASK_SERVER_SECRET_KEY",
    ):
        assert ":?" in env[key], key


def test_command_line_has_no_credentials(compose: dict[str, Any]) -> None:
    cmd = " ".join(services(compose)["mlflow"]["command"])
    assert "postgresql://" not in cmd and "password" not in cmd.lower()
    assert "--app-name basic-auth" in cmd and "--serve-artifacts" in cmd


def test_backup_is_on_demand_profile(compose: dict[str, Any]) -> None:
    assert services(compose)["backup"]["profiles"] == ["backup"]


def test_restart_policy_for_long_running_services(compose: dict[str, Any]) -> None:
    for name in ("postgres", "mlflow"):
        assert services(compose)[name]["restart"] == "unless-stopped"
