# `xullm` — 在自己电脑上私密运行大模型

[English](README.md) · [简体中文](README.zh-CN.md) · [官网](https://xullm.xulang.org/zh/)

`xullm`（`github.com/nouoxu/xullm`）是一款轻巧的一体化本地 AI 工具，让你在自己的电脑（**macOS** / **Linux**，`arm64` / `x86_64`）上直接运行、对话、部署、压缩和微调开源大语言与视觉模型 —— 数据不出本机、无需云端订阅费，也不用折腾复杂的 Python 或 CUDA 环境。

## 主要用途与优点

- **离线私密对话，零云端费用**：一条命令即可开始流式问答或多轮对话（`xullm run` / `xullm chat`），并自带开箱即用的网页聊天界面。
- **无缝对接现有 AI 工具**：内置兼容 OpenAI、Anthropic 与 Ollama 的本地接口，常用的编程助手与第三方客户端可直接切到本地模型。
- **看懂图片，稳定输出结构化内容**：支持搭配视觉模型分析图片，也能按指定的 JSON 格式严格输出，方便自动化流程与工具调用。
- **轻巧省心，直接充分利用本机性能**：单个轻量程序即可启动，按需流式读取模型文件节省内存，支持多核 CPU 与 Apple Silicon GPU 加速，无需安装 Python 或额外运行时。
- **本地压缩与个性化微调**：一键把大型模型压缩成更省内存的 GGUF 格式（`quantize`），方便管理本地模型（`models`），并支持用自己的数据做轻量微调（`train-lora`、`train-dpo`、`train-grpo`、`train-distill`）。

<details>
<summary>内部模块结构（面向贡献者）</summary>

- [main.xu](main.xu)：CLI 入口，委托给 `@cli`。
- [common/](common/)、[mcore/](mcore/)、[tokenizer/](tokenizer/)、[sampler/](sampler/)：基础工具、模型配置与缓存、分词器、对话模板与采样。
- [engine/](engine/)、[loader/](loader/)、[gpu_metal/](gpu_metal/)、[mt/mod.xu](mt/mod.xu)：前向推理、多格式加载、Metal GPU 与 CPU 多线程加速。
- [serve/](serve/)、[train/](train/)、[cli/](cli/)、[vision/mod.xu](vision/mod.xu)、[gbnf/mod.xu](gbnf/mod.xu)、[quantize/mod.xu](quantize/mod.xu)、[models/mod.xu](models/mod.xu)：HTTP 服务与网页聊天、微调训练、命令行、视觉理解、语法约束、离线压缩与模型管理。

</details>

## 支持格式与架构

- **模型容器**：HuggingFace 目录（`config.json` + 单文件或分片 `model.safetensors` + `tokenizer.json` / `tokenizer_config.json`，支持 `F32`/`F16`/`BF16`/`F8_E4M3`）、单文件 SafeTensors 与流式 GGUF（`F32`、`F16`、`BF16`、`F8_E4M3`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q8_0`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`，含 `p4k4` SIMD 重排与 `--q8k-act` / `--f32-act` 整数激活点积）。
- **模型架构**：LLaMA、Qwen2 / Qwen3（`qkv` 偏置、`qk_norm`、`attention.key_length`）、Gemma / Gemma2、Mistral（滑动窗口）、MoE 混合专家（Mixtral、Qwen2-MoE、DeepSeek 共享专家）、MLA 多头潜在注意力（DeepSeek-V2/V3/R1）、**Mamba SSM 与混合架构**（含投机解码拒绝时状态快照回放回滚）、**VLM 多模态（`--mmproj`）** 及内联 `<image>` 交织、部分 RoPE、交错/NeoX RoPE（`--rope-type auto|norm|neox`）与线性/YaRN RoPE 缩放。
- **分词器与对话模板**：SentencePiece BPE、GPT-2 字节级 BPE、`ids:1,2,3` 显式输入与自动模板检测（ChatML / Llama-3 / Gemma / Mistral）。

## 构建与验证

```sh
make check
make build
make test
```

- `make build`：启用 `--tensor-fusion --tensor-fast-math` 编译 `build/xullm`。
- `make build-strict`：仅启用 `--tensor-fusion` 编译严格浮点模式 `build/xullm-strict`。
- `make bench-cpp`：与 Clang C++（`-O3` / `-O3 -ffast-math`）进行同构推理基准对比。
- `make bench-llamacpp MODEL=/path/to/model.gguf`：与 `llama.cpp` 对比分词、贪婪解码一致性、吞吐与内存占用。

## 快速开始

```sh
# 单轮流式生成（Apple Silicon 默认自动启用 Metal GPU、自动线程数、ctx=4096、f16 KV 与对话模板）
./build/xullm run model.gguf "用三句话解释 PagedAttention。"

# 交互式多轮对话 REPL（支持 KV 前缀复用与 /help、/reset、/stats 等斜杠命令）
./build/xullm chat model.gguf -s "回答简洁。"

# 启动兼容 OpenAI/Anthropic/Responses/Ollama 服务与内置 Web Chat UI（http://127.0.0.1:8080/）
./build/xullm serve model.gguf --host 127.0.0.1 --port 8080 --gpu --kv-dtype f16
```

`~/.xu/models`（或 `--models-dir`）中的模型可直接按名称调用，无需写 `.gguf` 后缀；`models pull <url|hf://org/repo/file.gguf>` 支持自动推断本地文件名。

## 常用子命令

```sh
./build/xullm help [command]
./build/xullm <command> --help
./build/xullm --version

./build/xullm <run|chat|serve|generate|perplexity|inspect|bench|verify|quantize|models|merge-lora|train-*> <model_name|path> [args...] \
  [-p TEXT] [-s TEXT] [-n N] [-t F] [-k N] [--top-p F] [--min-p F] [--repeat-penalty F] [--greedy] [--raw] \
  [--ctx N] [--kv-dtype f32|f16|bf16|q8_0|fp8_e4m3fn|...] [--threads N] [--gpu|--cpu|-ngl N] \
  [--host H] [--port P] [--no-ui] [--max-slots N] [--api-key K] [-q|--quiet] [--json]
```

采样参数同时支持自然浮点数（如 `--temp 0.7`、`--top-p 0.9`、`--min-p 0.05`、`--repeat-penalty 1.1`）与旧版千分整数（`700`、`900`、`50`、`1100`）；未知命令或未知选项会直接报错并给出拼写建议。

## 已知边界

- **CPU + Apple Metal GPU 执行**：`xullm` 支持 `#sync/pool` 多线程与 `#tensor` MIR SIMD 融合 CPU 推理，并内置纯 Xu Apple Silicon Metal GPU 卸载（`--gpu` / `-ngl N`，见 `gpu_metal/`）。NVIDIA CUDA 与 Vulkan 后端仍位于 `packages/gpu` 与 `packages/llm_metal`。
- **不支持的 imatrix 类型**：暂不支持 `IQ1`–`IQ4` imatrix 量化格式。
- **CPU `f32` LoRA 训练**：后训练子命令仅在 CPU 上以 `f32` 更新 LoRA 适配器。


## 参考文献与致谢

本仓库涉及的学术论文、技术规范与开放标准完整致谢清单见 [REFERENCES.md](REFERENCES.md)（每次正式发布前强制核对并更新）。

## 许可证

MIT License — 详见 [LICENSE](LICENSE)。
