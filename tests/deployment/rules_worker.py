"""Serve this revision's scripted evaluator and model while the native rules CLI runs."""

import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from tests.e2e import test_rules_pipeline


def fixture_server(_address: tuple[str, int], handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    return ThreadingHTTPServer(("127.0.0.1", 14411), handler)


with (
    patch.object(test_rules_pipeline, "ThreadingHTTPServer", side_effect=fixture_server),
    patch.object(test_rules_pipeline, "_MODEL", "fixture/model"),
    test_rules_pipeline._services(empty=False),  # pyright: ignore[reportPrivateUsage]
):
    print("RULES_WORKER_READY", flush=True)
    subprocess.run(sys.argv[1:], check=True)
