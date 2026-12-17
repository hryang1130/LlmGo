> 🌐 [English](README.md) | **简体中文**

# LlmGo

单卡 Qwen3 推理引擎，支持分页 KV 缓存、连续批处理、流式输出和可选的 Go 网关。独立实验比较长输入整段处理与分块处理对活跃 Decode 请求的影响。

## 运行实验

在魔搭 GPU Notebook 上，clone 仓库后在仓库根目录执行以下命令。Python 环境需与 GPU 驱动匹配的 PyTorch；Notebook 镜像自带，只需补充下方依赖。

```bash
git clone <repo-url>
cd LlmGo
python -m pip install modelscope transformers safetensors
python engine/scripts/build_modelscope_probe.py   # 生成 out/modelscope/run.py
python out/modelscope/run.py                      # 下载 Qwen3-0.6B 并运行 benchmark
```

`run.py` 将引擎代码打包成单文件，因此也可以只上传 `out/modelscope/run.py`，在其所在目录执行 `python run.py`。脚本从魔搭下载 Qwen3-0.6B（支持时优先 BF16，否则 FP16），用 4 条短请求对照无干扰、2048 token 整段输入和 512 token 分块输入三种场景，每组运行 3 轮，当前目录生成包含逐步记录和汇总表的 ZIP。

无需权重的本地离线自检：`python out/modelscope/run.py --smoke-test`（仅需 PyTorch 和 safetensors）。CPU 回归测试：`python -m pytest engine/tests -q`。

## 启动推理服务

将 HF 权重与分词器放到 `models/Qwen3-0.6B`。在有 CUDA 的机器上启动执行器。

```bash
python -m engine.server --model models/Qwen3-0.6B --device cuda --dtype bfloat16 --host 127.0.0.1 --port 8081
```

可选的 [Go 网关](server/main.go) 需要 Go 1.22+。在另一个终端执行以下命令，默认监听 8080。

```bash
cd server
go run .
```

[引擎说明](engine/README.md) 包含服务端点、测试命令与已知限制。模型目录 `models/` 和实验输出 `out/` 不纳入版本管理。
