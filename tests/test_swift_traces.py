import importlib.util
import json
from pathlib import Path

import pytest


script = Path(__file__).resolve().parents[1] / "scripts/unit2/train_swift.py"
spec = importlib.util.spec_from_file_location("train_swift", script)
train_swift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train_swift)


def tool_call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def test_text_parallel_calls_and_observations_keep_order():
    row = {
        "tools": [{"type": "function", "function": {"name": "run_python"}}],
        "messages": [
            {"role": "user", "content": "Run both."},
            {"role": "assistant", "content": "First, I will check.",
             "tool_calls": [tool_call("run_python", {"code": "print(1)"}),
                            tool_call("run_python", '{"code": "print(2)"}')]},
            {"role": "tool", "content": "1"},
            {"role": "tool", "content": "2"},
            {"role": "assistant", "content": "Done."},
        ],
    }
    converted, trimmed = train_swift.convert_trace(row)
    assert trimmed == 0
    assert json.loads(converted["tools"]) == row["tools"]
    messages = converted["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "tool_call", "tool_call", "tool", "tool", "assistant"]
    assert messages[1]["content"] == "First, I will check."
    assert json.loads(messages[2]["content"]) == {"name": "run_python", "arguments": {"code": "print(1)"}}
    assert json.loads(messages[3]["content"])["arguments"] == {"code": "print(2)"}
    assert [m["content"] for m in messages[4:]] == ["1", "2", "Done."]


def test_tool_ending_keeps_last_real_supervised_turn():
    row = {"tools": "[]", "messages": [
        {"role": "user", "content": "Try it."},
        {"role": "assistant", "content": None, "tool_calls": [tool_call("run_python", {"code": "pass"})]},
        {"role": "tool", "content": "(no output)"},
    ]}
    converted, trimmed = train_swift.convert_trace(row)
    assert trimmed == 1
    assert [m["role"] for m in converted["messages"]] == ["user", "tool_call"]
    assert json.loads(converted["messages"][-1]["content"])["arguments"] == {"code": "pass"}


def test_invalid_arguments_cannot_silently_remove_a_tool_call():
    row = {"tools": [], "messages": [
        {"role": "user", "content": "Test."},
        {"role": "assistant", "tool_calls": [tool_call("run_python", "malformed JSON")]},
    ]}
    with pytest.raises(ValueError):
        train_swift.convert_trace(row)
