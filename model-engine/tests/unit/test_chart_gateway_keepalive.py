import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

CHART_PATH = Path(__file__).resolve().parents[3] / "charts" / "model-engine"
VALUES_PATH = CHART_PATH / "values_circleci.yaml"
ENTRYPOINT = "model_engine_server.entrypoints.start_fastapi_server"


def _gateway_args(*extra_args: str) -> List[str]:
    if shutil.which("helm") is None:
        pytest.skip("helm is not installed")

    command = [
        "helm",
        "template",
        "test-release",
        str(CHART_PATH),
        "-f",
        str(VALUES_PATH),
        "--show-only",
        "templates/gateway_deployment.yaml",
        *extra_args,
    ]
    rendered = subprocess.run(command, check=True, capture_output=True, text=True).stdout
    deployment: Dict[str, Any] = yaml.safe_load(rendered)
    return deployment["spec"]["template"]["spec"]["containers"][0]["args"]


def test_gateway_keeps_entrypoint_default_when_unset() -> None:
    # Unset passes no flag, so an image whose entrypoint has no --keep-alive still starts.
    assert _gateway_args() == ["python", "-m", ENTRYPOINT]


def test_gateway_passes_keep_alive_when_set() -> None:
    args = _gateway_args("--set", "gateway.keepAliveSeconds=3700")

    assert args == ["python", "-m", ENTRYPOINT, "--keep-alive", "3700"]


@pytest.mark.parametrize("value", ["0", "-5", "2.5", "abc"])
def test_gateway_refuses_keep_alive_that_is_not_a_positive_whole_number(value: str) -> None:
    # 0 in particular must not fall back to the 2s default this setting exists to replace.
    with pytest.raises(subprocess.CalledProcessError) as error:
        _gateway_args("--set", f"gateway.keepAliveSeconds={value}")
    assert "gateway.keepAliveSeconds must be a whole number of seconds, at least 1" in (
        error.value.stderr
    )
