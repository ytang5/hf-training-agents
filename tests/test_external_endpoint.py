"""External vLLM lifecycle checks for the standalone course scripts."""

import runpy
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
BASE_URL = "http://inference.example/v1"


@pytest.fixture(params=["unit1/evaluate.py", "unit1/evaluate_retention.py", "unit2/generate_traces.py"])
def external_client(request, monkeypatch):
    # Only the OpenAI model catalog participates in this part of the scripts.
    for package in ("datasets", "coding_env"):
        monkeypatch.setitem(sys.modules, package, Mock())
    client = Mock(spec=["models", "with_options"])
    client.with_options.return_value = client
    client.models.list.return_value.data = [SimpleNamespace(id="served-alias")]
    connect = Mock(return_value=nullcontext(client))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=connect))

    script = runpy.run_path(str(SCRIPTS / request.param))
    # Fail immediately even if a regression tries to poll a server indefinitely.
    monkeypatch.setattr(subprocess, "Popen", Mock(side_effect=AssertionError("unexpected local process")))
    monkeypatch.setattr(time, "sleep", Mock(side_effect=AssertionError("unexpected startup wait")))
    return script["model_client"], connect, client


def test_connects_to_existing_model(external_client):
    model_client, connect, client = external_client
    with model_client("served-alias", SimpleNamespace(base_url=BASE_URL)) as active:
        assert active is client
    assert connect.call_args.kwargs["base_url"] == BASE_URL
    client.models.list.assert_called_once_with()


def test_rejects_unknown_model_before_rollout(external_client):
    model_client, _, client = external_client
    with pytest.raises(ValueError) as error:
        with model_client("missing-model", SimpleNamespace(base_url=BASE_URL)):
            pytest.fail("started a rollout with a model the endpoint does not serve")
    assert "missing-model" in str(error.value)
    assert "served-alias" in str(error.value)
    client.models.list.assert_called_once_with()
