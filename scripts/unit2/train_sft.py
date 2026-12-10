# /// script
# dependencies = [
#     "trl==1.19.0",
#     "transformers==5.25.1",
#     "torch==2.15.0",
#     "datasets==5.2.0",
#     "trackio==0.46.0",
#     "peft==0.22.0",
# ]
# ///

"""
Unit 2: supervised fine-tuning on agent traces. Trains the student on the teacher's traces
collected by `generate_traces.py`, with the loss only on the assistant turns (the model's own
text and tool calls). The tool results stay in the sequence as context but don't count.

Local TRL reference run from the repository root:
    docker compose run --rm reference /workspace/scripts/unit2/train_sft.py --dataset training-agents-course/mbpp-teacher-traces --output-dir /runs/qwen3-reference
This local adaptation also saves merged LoRA weights when no Hub destination is set.
"""

import argparse
import json
from pathlib import Path

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SFT on teacher agent traces.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--output-dir", help="Directory for training outputs and the final local model.")
    parser.add_argument("--batch-size", type=int, default=SFTConfig.per_device_train_batch_size,
                        help="Number of training examples per device per microbatch.")
    parser.add_argument("--max-steps", type=int, default=SFTConfig.max_steps,
                        help="Positive values override the epoch count.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Defaults to 1e-5, or 1e-4 with --lora.")
    parser.add_argument("--lora", action="store_true", help="Train a LoRA adapter (r=16, all linear layers) and push the merged model.")
    parser.add_argument("--run-name", type=str, default="unit2-sft", help="Name of this run in Trackio.")
    parser.add_argument("--push-to", type=str, default=None, help="Private Hub repo for the trained model.")
    parser.add_argument("--trackio-space-id", type=str, default=None, help="Trackio Space for the training curves (created private, like the model repo). Off if not set.")
    return parser.parse_args()


def add_rope_theta(config: dict) -> bool:
    rope = config.get("rope_parameters") or {}
    if "rope_theta" in config or "rope_theta" not in rope:
        return False
    config["rope_theta"] = rope["rope_theta"]
    return True


def make_servable_by_vllm(repo_id: str, base_model: str) -> None:
    """Patch a pushed checkpoint so vLLM serves it reliably.

    Copies the base model's tokenizer files (training doesn't change them) and a top-level
    `rope_theta` next to `rope_parameters` in the config.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        try:
            path = hf_hub_download(base_model, name)
        except Exception:
            continue
        api.upload_file(path_or_fileobj=path, path_in_repo=name, repo_id=repo_id)
    config = json.load(open(hf_hub_download(repo_id, "config.json")))
    if add_rope_theta(config):
        api.upload_file(
            path_or_fileobj=json.dumps(config, indent=2).encode(), path_in_repo="config.json", repo_id=repo_id
        )


def main() -> None:
    args = parse_args()
    if args.learning_rate is None:
        args.learning_rate = 1e-4 if args.lora else 1e-5
    dataset = load_dataset(args.dataset, split="train").select_columns(["messages", "tools"])
    # Render the traces with thinking off, as the agent runs at evaluation. The prompt then ends
    # with the empty thinking block, so it stays out of the loss like the rest of the prompt.
    dataset = dataset.map(lambda _: {"chat_template_kwargs": {"enable_thinking": False}})
    print(f"[sft] {len(dataset)} traces from {args.dataset}", flush=True)

    peft_config = None
    if args.lora:
        from peft import LoraConfig

        peft_config = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")

    trainer = SFTTrainer(
        model=args.model,
        train_dataset=dataset,
        peft_config=peft_config,
        args=SFTConfig(
            output_dir=args.output_dir or args.model.split("/")[-1].lower() + "-sft",
            per_device_train_batch_size=args.batch_size,
            max_steps=args.max_steps,
            assistant_only_loss=True,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            lr_scheduler_type="cosine",
            warmup_steps=0.05,  # a float is a fraction of the total steps (transformers v5)
            gradient_accumulation_steps=2,
            max_length=4096,
            logging_steps=5,
            report_to="trackio" if args.trackio_space_id else "none",
            trackio_space_id=args.trackio_space_id,
            project="training-agents-course",
            run_name=args.run_name,
            save_strategy="no",
            push_to_hub=args.push_to is not None and not args.lora,
            hub_model_id=args.push_to,
            hub_private_repo=True,
        ),
    )
    trainer.train()
    if args.push_to and args.lora:
        # Merge the adapter into the base weights, so the evaluation can serve the model with vLLM as is.
        merged = trainer.model.merge_and_unload()
        merged.push_to_hub(args.push_to, private=True)
        trainer.processing_class.push_to_hub(args.push_to, private=True)
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[sft] pushed the merged LoRA model to {args.push_to} (private)", flush=True)
    elif args.push_to:
        trainer.push_to_hub(tags=["training-agents-course"])
        make_servable_by_vllm(args.push_to, base_model=args.model)
        print(f"[sft] pushed to {args.push_to} (private)", flush=True)
    else:
        target = Path(trainer.args.output_dir)
        if args.lora:
            trainer.model.merge_and_unload().save_pretrained(target)
        else:
            trainer.save_model(str(target))
        trainer.processing_class.save_pretrained(target)
        config_path = target / "config.json"
        config = json.loads(config_path.read_text())
        if add_rope_theta(config):
            config_path.write_text(json.dumps(config, indent=2) + "\n")
        print(f"[sft] saved full model to {target}", flush=True)


if __name__ == "__main__":
    main()
