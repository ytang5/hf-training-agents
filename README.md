[![Training Agents](brand/readme-banner-1280x400.png)](https://huggingface.co/learn/training-agents-course)

# Training Agents on Local Hardware

Run the Hugging Face Training Agents course on your own machine. Unit 1 can use an existing vLLM endpoint from a lightweight CPU container. Unit 2 trains a Qwen3 student with ms-swift on one NVIDIA GPU, saves weights locally, and evaluates the exported student on the same MBPP tasks. Public models and datasets download from the Hugging Face Hub. The local exercises require no HF Jobs account.

**中文快速指引**　已有 vLLM 服务时，从下方 Unit 1 的 `client` 开始。训练用 `train` 和 ms-swift，默认使用公开教师轨迹，完成后在 `runs/` 找到合并模型。课程原版 TRL 全参训练保留在 `reference` 中。

## Start here

| Goal | Entry point |
| --- | --- |
| Set up Docker, storage and GPU access | [Unit 0 setup](units/en/unit0/setup.mdx) |
| Run the coding agent against MBPP | [Unit 1 hands-on](units/en/unit1/hands-on.mdx) |
| Train on teacher traces or generate your own | [Unit 2 hands-on](units/en/unit2/hands-on.mdx) |
| Compare the base model with a trained checkpoint | [Unit 2 evaluation](units/en/unit2/evaluate.mdx) |

Install Docker with the Compose plugin (2.30 or later for GPU services). The GPU services require a compatible NVIDIA driver and NVIDIA Container Toolkit. An accessible OpenAI-compatible vLLM endpoint with automatic tool calling is sufficient for the CPU client. Clone the repository, then run the remaining commands from its root in Bash:

```bash
git clone https://github.com/ytang5/hf-training-agents.git
cd hf-training-agents
mkdir -p cache runs
export LOCAL_UID=$(id -u) LOCAL_GID=$(id -g)
set -o pipefail
docker compose build client train
docker compose run --rm train -c 'import torch, importlib.metadata as m; x=torch.ones((32,32),device="cuda",dtype=torch.bfloat16,requires_grad=True); (x@x).mean().backward(); print(m.version("ms-swift"), torch.cuda.get_device_name(), x.grad[0,0].item())'
```

Build only `client` for inference against an existing endpoint. `train` installs ms-swift 4.4.1 and PyTorch 2.11.0 with CUDA 12.8. This is the stack used on the ARM64 NVIDIA GB10. The default build uses public base images. If your own machine already has that stack in a local Docker image, you can set `SWIFT_BASE` in an untracked `.env` to reuse its layers.

## Unit 1 · Connect an existing vLLM

From the container, use an address that reaches the service. Docker maps `host.docker.internal` to the host gateway. A service on another machine can be reached through its LAN address. The service must listen on an interface reachable from the container. The example uses the reference Spark’s Qwen3-1.7B endpoint on port 8002. On another deployment, use the port of your model server and one of the IDs returned by that server’s `/v1/models`.

```bash
BASE_URL=http://host.docker.internal:8002/v1
docker compose run --rm -T client -c 'import sys,httpx; r=httpx.get(sys.argv[1]+"/models"); r.raise_for_status(); print([m["id"] for m in r.json()["data"]])' "$BASE_URL"
MODEL_ID=Qwen/Qwen3-1.7B

docker compose run --rm -T client /workspace/scripts/unit1/evaluate.py \
  --base-url "$BASE_URL" --models "$MODEL_ID" --num-problems 1 --num-samples 1 \
  --concurrency 1 --max-tokens 512 --print-samples 1 2>&1 | tee runs/unit1-smoke.log
```

The script starts OpenEnv inside the client container. Look for a tool call, a tool response, and an `[eval] RESULT` line. A score of zero can be a genuine wrong answer; check for `problem failed` before interpreting it. For a key-protected local endpoint, pass `-e VLLM_API_KEY` to `docker compose run` with the variable set in your shell. `--env-url` addresses OpenEnv. `--base-url` addresses inference. For the course baseline, serve `Qwen/Qwen3-1.7B` using the Hermes tool parser. A different served model produces its own baseline.

## Unit 2 · Train with ms-swift

This smoke run downloads the public student weights (~4 GB) and teacher data, converts four traces, takes one LoRA optimizer step, and merges the adapter. Choose an empty output directory for each run.

```bash
docker compose run --rm -T train /workspace/scripts/unit2/train_swift.py \
  --model Qwen/Qwen3-1.7B --dataset training-agents-course/mbpp-teacher-traces \
  --lora --limit 4 --batch-size 1 --gradient-accumulation-steps 1 \
  --max-steps 1 --output-dir /runs/swift-smoke 2>&1 | tee runs/swift-smoke.log
```

The run writes Swift JSONL to `runs/swift-smoke/traces.jsonl` and exports the model at `runs/swift-smoke/model`. To inspect all 1,380 converted examples first, use `--convert-only --output-dir /runs/converted` with no sample limit. To train using your own validated trajectories, pass a Parquet file or train-split dataset directory mounted under `/runs`. For a two-epoch LoRA run, remove `--limit` and `--max-steps`, use a new output directory, and set the desired effective batch size. On one GPU, microbatch 1 with 16 accumulation steps gives the course reference batch of 16. Omit `--lora` for full-parameter SFT.

Swift trains all assistant rounds, including tool-call arguments. The converter preserves assistant text accompanying a tool call. It trims a final tool observation when no later assistant target follows and reports how many traces were affected. The Hermes and TRL Qwen3 templates can differ at whitespace boundaries. For the upstream trainer and its exact assistant masks, build `reference` and follow [the TRL exercise](units/en/unit2/hands-on.mdx).

## Evaluate the exported model

To reuse an existing server, make the exported directory visible to that server, load the exported **student** as a model, then pass its served ID to the Unit 1 command. For a paired comparison in a single run, the external endpoint must expose both IDs. Alternatively, the optional `eval` image loads the two checkpoints **in sequence** on one GPU. This command uses the course's base tokenizer for both:

```bash
docker compose build eval
docker compose run --rm -T eval /workspace/scripts/unit1/evaluate.py \
  --models Qwen/Qwen3-1.7B /runs/swift-smoke/model --tokenizer Qwen/Qwen3-1.7B \
  --max-model-len 4096 --num-problems 1 --num-samples 1 --concurrency 1
```

The self-hosted vLLM memory fraction defaults to 0.20 for small-model trials and is adjustable through `COURSE_GPU_MEMORY_FRACTION`. Reserve enough unified memory when other services share a Spark. The full evaluation uses 257 problems and three samples per problem. [Local evaluation walkthrough](units/en/unit2/evaluate.mdx)

## Validation

On an ARM64 DGX Spark (GB10), the CPU client completed one MBPP problem through an existing tool-capable vLLM service and local OpenEnv. In a separate run, ms-swift trained Qwen3-1.7B for one BF16 LoRA optimizer step using a four-trace subset, merged the adapter, and reloaded the exported model for generation. These smoke checks exercise the local interfaces. Use the full paired evaluation to measure the effect of training.

## Repository and upstream updates

This Apache-2.0 adaptation retains the upstream Git history, course order, and paths. The starting point is [Hugging Face's course at 185f1b4](https://github.com/huggingface/training-agents-course/tree/185f1b4fa5835c6fcdd715e7e7bb8b199d7a67a0). The checkout covers Units 0–2. Source lessons live in `units/en/`, runnable exercises in `scripts/unitN/`, and tests in `tests/`. Caches, checkpoints and experiment logs under `cache/` and `runs/` are local to each checkout.

To compare a new upstream release, register the source remote once and inspect the changes:

```bash
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/huggingface/training-agents-course.git
git fetch upstream
git log --oneline HEAD..upstream/main
```

Run the regression tests with `uvx pytest tests/`. To preview the lessons with Hugging Face's doc-builder, use `uvx --from hf-doc-builder --with watchdog doc-builder preview training-agents-course units/en --not_python_module`.

## Instructors

- [Sergio Paniego](https://huggingface.co/sergiopaniego), Hugging Face
- [Ben Burtenshaw](https://huggingface.co/burtenshaw), Hugging Face

## Citing the course

```bibtex
@misc{training-agents-course,
  author = {Paniego, Sergio and Burtenshaw, Ben},
  title = {Training Agents},
  year = {2026},
  howpublished = {\url{https://github.com/huggingface/training-agents-course}},
  note = {GitHub repository},
}
```
