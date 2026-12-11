"""
Starts the Gateway Service.

You can do this with `start-fastapi-server`.
"""

import argparse
import subprocess
from typing import List

DEFAULT_KEEP_ALIVE_SECONDS = 2


def start_gunicorn_server(
    port: int, num_workers: int, debug: bool, keep_alive: int = DEFAULT_KEEP_ALIVE_SECONDS
) -> None:
    """Starts a GUnicorn server locally."""
    additional_args: List[str] = []
    if debug:
        additional_args.extend(["--reload", "--timeout", "0"])
    command = [
        "gunicorn",
        "--bind",
        f"[::]:{port}",
        "--timeout",
        "60",
        "--graceful-timeout",
        "60",
        "--keep-alive",
        f"{keep_alive}",
        "--worker-class",
        "model_engine_server.api.worker.LaunchWorker",
        "--workers",
        f"{num_workers}",
        *additional_args,
        "model_engine_server.api.app:app",
    ]

    subprocess.run(command, check=True)


def entrypoint():
    """Entrypoint for starting a local server."""

    # We can probably use asyncio since this service is going to be more I/O bound.
    parser = argparse.ArgumentParser(description="Hosted Inference Server")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--debug", "-d", action="store_true")
    parser.add_argument(
        "--keep-alive",
        type=int,
        default=DEFAULT_KEEP_ALIVE_SECONDS,
        help=(
            "Seconds an idle client connection stays open. Behind a proxy that pools "
            "connections to this server (e.g. an Istio sidecar), set it above the proxy's "
            "idle timeout, or the server can close a connection as the proxy reuses it."
        ),
    )
    args = parser.parse_args()
    if args.keep_alive < 1:
        parser.error("--keep-alive must be at least 1")

    start_gunicorn_server(args.port, args.num_workers, args.debug, args.keep_alive)


if __name__ == "__main__":
    entrypoint()
