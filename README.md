> 🌐 **English** | [简体中文](README.zh-CN.md)

# LlmGo

Single-GPU Qwen3 inference with a paged KV cache, continuous batching, streaming output and an optional Go gateway. A standalone experiment compares how full and chunked prefill affect active decode requests.

## Run the experiment

On a ModelScope GPU notebook, clone the repo and run these commands from the repository root. The Python environment needs a PyTorch build matching the GPU driver; the notebook image ships one, so only the extra dependencies below are required.

```bash
git clone <repo-url>
cd LlmGo
python -m pip install modelscope transformers safetensors
python engine/scripts/build_modelscope_probe.py   # generates out/modelscope/run.py
python out/modelscope/run.py                      # downloads Qwen3-0.6B and runs the benchmark
```

`run.py` bundles the engine code into a single file, so you can also upload just `out/modelscope/run.py` and run `python run.py` in its directory. It downloads Qwen3-0.6B from ModelScope (BF16 when supported, else FP16), then runs 4 short requests under three conditions — no interference, a full 2048-token prompt, and 512-token chunks — for 3 rounds each, and writes a ZIP with per-step records and a summary.

For a local offline check without weights, run `python out/modelscope/run.py --smoke-test` (needs only PyTorch and safetensors). CPU regression tests run with `python -m pytest engine/tests -q`.

## Start the inference service

Place HF weights and tokenizer files in `models/Qwen3-0.6B`. Start the executor on a CUDA host.

```bash
python -m engine.server --model models/Qwen3-0.6B --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8081
```

The optional [Go gateway](server/main.go) requires Go 1.22+. Run it in another terminal to listen on port 8080 by default.

```bash
cd server
go run .
```

See the [engine notes](engine/README.md) for endpoints, tests and known limitations. Model weights in `models/` and results in `out/` are excluded from version control.
