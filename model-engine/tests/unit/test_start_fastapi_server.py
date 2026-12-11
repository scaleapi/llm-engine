from typing import List
from unittest import mock

import pytest
from model_engine_server.entrypoints import start_fastapi_server


def _gunicorn_command(argv: List[str]) -> List[str]:
    with (
        mock.patch.object(start_fastapi_server.subprocess, "run") as run,
        mock.patch("sys.argv", ["start-fastapi-server", *argv]),
    ):
        start_fastapi_server.entrypoint()
    run.assert_called_once()
    return run.call_args.args[0]


def _flag_value(command: List[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_keep_alive_defaults_to_two_seconds() -> None:
    assert _flag_value(_gunicorn_command([]), "--keep-alive") == "2"


def test_keep_alive_is_passed_to_gunicorn() -> None:
    command = _gunicorn_command(["--keep-alive", "3700"])

    assert _flag_value(command, "--keep-alive") == "3700"
    assert command.count("--keep-alive") == 1


def test_keep_alive_below_one_is_refused() -> None:
    with pytest.raises(SystemExit):
        _gunicorn_command(["--keep-alive", "0"])
