"""Train the course's Qwen3 coding agent with ms-swift 4.4.1 on a single GPU."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def convert_trace(row: dict) -> tuple[dict, int]:
    """Convert OpenAI tool calls to Swift roles, preserving all teacher-generated content."""
    tools = row["tools"]
    if isinstance(tools, str):
        tools = json.loads(tools)
    if not isinstance(tools, list):
        raise ValueError("tools must be a list of tool definitions")
    messages = []
    for message in row["messages"]:
        role = message["role"]
        content = message.get("content")
        if role == "assistant":
            calls = message.get("tool_calls") or []
            if content or not calls:
                if not isinstance(content, str):
                    raise ValueError("assistant message has neither text nor a tool call")
                messages.append({"role": "assistant", "content": content})
            for call in calls:
                function = call["function"]
                arguments = function["arguments"]
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                if not isinstance(arguments, dict) or not function["name"]:
                    raise ValueError("tool call requires a name and an arguments object")
                body = {"name": function["name"], "arguments": arguments}
                messages.append({"role": "tool_call", "content": json.dumps(body, ensure_ascii=False)})
        elif role in {"system", "user", "tool"} and isinstance(content, str):
            messages.append({"role": role, "content": content})
        else:
            raise ValueError(f"unsupported role or content for {role!r}")

    # A trace can end immediately after the teacher calls a tool. Its final observation
    # conditions no subsequent target. Keep the actual call as Swift's last assistant turn.
    trailing_observations = 0
    while messages and messages[-1]["role"] == "tool":
        messages.pop()
        trailing_observations += 1
    if not messages or messages[-1]["role"] not in {"assistant", "tool_call"}:
        raise ValueError("trace has no final assistant text or tool call")
    return {"messages": messages, "tools": json.dumps(tools, ensure_ascii=False)}, trailing_observations


def write_dataset(source: str, destination: Path, limit: int | None) -> None:
    from datasets import load_dataset

    if Path(source).is_file():
        dataset = load_dataset("parquet", data_files={"train": source}, split="train")
    else:
        dataset = load_dataset(source, split="train")
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    if not len(dataset):
        raise ValueError("training dataset is empty")

    affected = 0
    with TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging) / destination.name
        with staged.open("w", encoding="utf-8") as handle:
            for i, row in enumerate(dataset):
                try:
                    trace, trimmed = convert_trace(row)
                except (KeyError, ValueError, TypeError) as error:
                    raise ValueError(f"Invalid trace at row {i}, task_id={row.get('task_id')}: {error}") from error
                affected += bool(trimmed)
                handle.write(json.dumps(trace, ensure_ascii=False) + "\n")
        # Publish only a complete dataset. Two invocations cannot overwrite each other's output.
        os.link(staged, destination)
    print(f"[swift] Wrote all {len(dataset)} selected traces to {destination}. "
          f"Removed trailing tool observations from {affected} traces.", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="Qwen3 model ID or local model directory.")
    parser.add_argument("--dataset", default="training-agents-course/mbpp-teacher-traces",
                        help="Hub dataset, local train-split directory, or a Parquet file.")
    parser.add_argument("--output-dir", type=Path, required=True, help="A new or empty directory for this run.")
    parser.add_argument("--lora", action="store_true", help="Use rank-16 LoRA and export merged weights.")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, help="Defaults to 1e-5 for full SFT or 1e-4 for LoRA.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device microbatch size on Spark.")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--max-steps", type=int, help="Positive optimizer step cap overriding epochs.")
    parser.add_argument("--limit", type=int, help="Use the first N traces for a smoke test.")
    parser.add_argument("--convert-only", action="store_true", help="Write Swift training JSONL and exit.")
    args = parser.parse_args()
    for name in ("epochs", "learning_rate", "batch_size", "gradient_accumulation_steps", "max_length",
                 "max_steps", "limit"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def main():
    args = parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit(f"Choose a new or empty --output-dir to keep runs separate: {out}")
    data = out / "traces.jsonl"
    write_dataset(args.dataset, data, args.limit)
    if args.convert_only:
        return

    training_dir = out / "checkpoints"
    model_dir = out / "model"
    command = [
        "swift", "sft", "--model", args.model, "--model_type", "qwen3", "--template", "qwen3",
        "--use_hf", "true", "--dataset", str(data), "--agent_template", "hermes",
        "--enable_thinking", "false", "--loss_scale", "ignore_empty_think", "--strict", "true",
        "--tuner_type", "lora" if args.lora else "full", "--torch_dtype", "bfloat16",
        "--num_train_epochs", str(args.epochs), "--per_device_train_batch_size", str(args.batch_size),
        "--gradient_accumulation_steps", str(args.gradient_accumulation_steps),
        "--learning_rate", str(args.learning_rate or (1e-4 if args.lora else 1e-5)),
        "--max_length", str(args.max_length), "--truncation_strategy", "right",
        "--lr_scheduler_type", "cosine", "--warmup_ratio", "0.05",
        "--add_version", "false", "--output_dir", str(training_dir), "--report_to", "none",
        "--save_strategy", "epoch", "--save_only_model", "true", "--save_total_limit", "1",
        "--logging_steps", "1", "--dataloader_num_workers", "0",
    ]
    if args.max_steps:
        command.extend(["--max_steps", str(args.max_steps)])
    if args.lora:
        command.extend(["--lora_rank", "16", "--lora_alpha", "32", "--target_modules", "all-linear"])
    subprocess.run(command, check=True)
    checkpoints = [p for p in training_dir.glob("checkpoint-*") if p.name.rsplit("-", 1)[-1].isdigit()]
    if not checkpoints:
        raise RuntimeError(f"Training finished without a checkpoint under {training_dir}")
    last = max(checkpoints, key=lambda p: int(p.name.rsplit("-", 1)[-1]))
    if args.lora:
        subprocess.run(["swift", "export", "--use_hf", "true", "--adapters", str(last),
                        "--merge_lora", "true", "--output_dir", str(model_dir)], check=True)
    else:
        model_dir.symlink_to(last.relative_to(out), target_is_directory=True)
    print(f"[swift] Full model for vLLM: {model_dir}", flush=True)


if __name__ == "__main__":
    main()
