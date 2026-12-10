ARG SWIFT_BASE=python:3.12-slim
FROM ghcr.io/astral-sh/uv:0.11.30 AS uv-tool
FROM python:3.12-slim AS python-base
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv-tool /uv /usr/local/bin/uv
WORKDIR /workspace
ENTRYPOINT ["python3"]

FROM python-base AS client
# Only the API client and the isolated coding environment run in this image.
COPY scripts/unit1/evaluate.py /tmp/evaluate.py
RUN python -c 'import pathlib,tomllib; s=pathlib.Path("/tmp/evaluate.py").read_text().split("# /// script\n",1)[1].split("# ///",1)[0]; deps=tomllib.loads("\n".join(line.removeprefix("# ") for line in s.splitlines()))["dependencies"]; pathlib.Path("/tmp/client.txt").write_text("\n".join(d for d in deps if not d.startswith(("vllm==","transformers=="))))' \
    && uv pip install --system --no-cache -r /tmp/client.txt
COPY scripts /workspace/scripts

FROM python-base AS reference
COPY scripts/unit2/train_sft.py /tmp/train_sft.py
RUN uv pip install --system --no-cache -r /tmp/train_sft.py
COPY scripts /workspace/scripts

FROM vllm/vllm-openai:v0.29.0 AS eval
USER root
RUN command -v git >/dev/null || (apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*)
COPY scripts/unit1/evaluate.py /tmp/evaluate.py
RUN uv pip install --system --no-cache -r /tmp/evaluate.py
COPY scripts /workspace/scripts
ENTRYPOINT ["python3"]

FROM ${SWIFT_BASE} AS train
USER root
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
RUN command -v git >/dev/null || (apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*)
RUN python -m pip install --no-cache-dir 'torch==2.11.0' --index-url "${TORCH_INDEX_URL}" \
    && python -m pip install --no-cache-dir ms-swift==4.4.1 transformers==5.12.1 \
        peft==0.19.1 trl==0.29.1 datasets==4.8.4 accelerate==1.14.0
COPY scripts /workspace/scripts
WORKDIR /workspace
ENTRYPOINT ["python3"]
