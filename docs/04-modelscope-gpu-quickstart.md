# LlmGo 单卡干扰实验 · 魔搭 GPU 运行指南

**克隆仓库，在仓库根目录执行 `python run.py`。** 根目录的 `run.py` 定义 `main()` 负责编排，实验逻辑在 `experiment/M4/bench_interference.py`，后者引用 `engine/` 内的核心模块（config / cache / core 等）。

```bash
git clone <repo-url>
cd LlmGo
python run.py
```

## 1. 在魔搭运行

1. 打开 [我的 Notebook](https://www.modelscope.cn/my/mynotebook)，选择免费 GPU 环境。实例已运行时直接进入 JupyterLab，否则先启动。无需开通付费实例。
2. 通过 Launcher 打开 **Terminal**，把仓库 clone 下来并 `cd` 进入仓库根目录。首次运行先补依赖（镜像自带 CUDA 版 PyTorch，无需重装）：
   ```bash
   python -m pip install modelscope transformers safetensors
   ```
3. 运行上面的一条命令。默认从魔搭下载或复用 Qwen3-4B，优先使用 BF16，设备不支持时使用 FP16。先验证、预热，再测 3 个场景各 3 轮。终端按组打印进度。
4. 等到 `LLMGO_COMPLETE gpu`，刷新文件区，在输出目录中右键下载 `llmgo_gpu_时间戳_results.zip`。另有同名时间戳目录可查看原始文件。请先确认本地 ZIP 可以打开，再回到魔搭控制台停止 GPU 并核实状态为“已停止”。脚本不会自动关机。
5. 将结果 ZIP 发到当前聊天或放入本机 `LlmGo\out\modelscope\`，保留完整原始数据。

## 2. 读懂结果

4 条短请求各输入 128 个 token，完成初始 Prefill 后做 32 步批量 Decode。前 4 步后插入长请求，生成其第一个 token 即结束该长请求的计时。3 轮轮换测试顺序，表中显示各组中位数。

| chunk | 场景 |
|---|---|
| 0 | 短请求持续生成，无长输入 |
| 2048 | 一次处理 2048 个输入 token |
| 512 | 同一输入分成 4 块，每块后推进一次短请求 Decode |

- `check.json` 检查有限值、相对 L2 和 9 个位置的 Top-1 一致性。`summary.json` 中 `same_short_tokens` 和 `same_long_token` 应为 true，`free_pages` 应为 64。
- `summary.csv` 可直接查看最大 Decode 步间隔、长请求首 token 时间、短请求吞吐和 PyTorch 峰值已分配显存。终端显示的相对变化按 `分块值 / 整段值 - 1` 计算，负数表示用时下降。
- `runs.jsonl` 默认应有 9 行，记录每轮的逐步间隔、Prefill 耗时和生成 ID。`inputs.json`、`manifest.json`、`versions.json` 记录输入、设备、精度、软件版本与脚本摘要。
- [这项实验](../experiment/M4/bench_interference.py)使用固定输入和固定生成步数，绕过分词耗时、HTTP 与排队。最大步间隔不能当作线上 ITL P99，正式服务压测见 [LlmGo 开发文档第 7 节](01-llmgo-serving.md#bench)。

## 3. 可选参数与排错

模型与显存提示（以 RTX 4080 16GB 为例，BF16）：
- 推荐 **Qwen3-4B**：权重约 7.5 GiB，64 页 × 256 token = 16384 token 的 KV 池约 2.25 GiB（每 token 144 KiB），加上激活/工作区峰值约 11–12 GiB，可放进 16GB。
- 若显存或内存吃紧，可用 **Qwen3-1.7B** 作为回退（权重约 3.4 GiB，每 token KV 112 KiB），把本地目录传给 `--model` 即可。
- **Qwen3-8B** 仅 BF16 权重就约 15.2 GiB，再加 KV 池会超过 16GB，本引擎不支持量化权重，不建议在本卡运行。

| 需要 | 操作 |
|---|---|
| 已有本地 HF 格式权重 | `python run.py --model /实际路径/Qwen3-4B`，跳过魔搭下载 |
| 增加重复次数 | `python run.py --rounds 6`，共 18 组测量 |
| 本地离线验证 | `python run.py --smoke-test`，只需 PyTorch 和 safetensors。输出标记为 `cpu_smoke`，仅用于检查流程 |
| 缺少 Python 依赖 | 在 GPU 镜像默认终端运行 `python -m pip install modelscope transformers safetensors`。保留镜像自带的 CUDA 版 PyTorch |
| 未检测到 CUDA | 核实进入了免费 GPU 环境，运行 `nvidia-smi` 查看设备。脚本不会静默改跑 CPU |
| `REVIEW_REQUIRED` | 数值或页回收需复核。下载 ZIP，先看 `check.json` 与 `summary.json` |
| `LLMGO_FAILED` | 下载诊断 ZIP，查看 `error.txt`。若脚本在导入阶段失败而没有生成 ZIP，保留终端异常末尾。暂时不排查时先停机 |

编排入口在根目录 `run.py`，实验逻辑维护在 `experiment/M4/bench_interference.py` 与它引用的 `engine/` 核心模块中。
