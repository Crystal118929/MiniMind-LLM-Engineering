# MiniMind 轻量级大语言模型训练与部署平台

> 基于开源 MiniMind 项目的端到端 LLM 工程实践：从预训练、监督微调、LoRA
> 适配，到模型评估、推理服务和 Web 交互界面。

**个人项目仓库：**
https://github.com/Crystal118929/MiniMind-LLM-Engineering\
**上游项目：** https://github.com/jingyaogong/minimind

------------------------------------------------------------------------

## 1. 项目简介

本项目基于 [MiniMind](https://github.com/jingyaogong/minimind)
开源代码开展工程实践，在单张 NVIDIA RTX 3090 24GB GPU 上完成约 64M 参数
Decoder-only Transformer 的训练与部署流程。

项目覆盖：

-   从随机初始化开始进行语言模型预训练（Pretraining）。
-   基于预训练权重进行全参数监督微调（Full SFT）。
-   基于 Full SFT 模型进行 LoRA 参数高效微调。
-   对 Pretrain、Full SFT、Full SFT + LoRA
    三个模型进行推理和生成行为评估。
-   使用 FastAPI 提供 OpenAI 风格的 Chat Completions 接口和 SSE
    流式生成。
-   使用 Streamlit 提供 Web 聊天界面。
-   记录统一配置下的推理延迟、TTFT、Decode
    吞吐量、显存分配和权重文件大小。

> **项目边界说明：** Transformer 模型架构和基础训练框架来自上游
> MiniMind。本仓库的个人工程工作主要包括训练复现、LoRA 实验、评估与
> Benchmark 脚本、生成行为分析、API/WebUI
> 集成及实验文档，不将上游架构描述为个人原创。

## 2. 硬件与软件环境

  项目                 配置
  -------------------- -----------------------------------
  GPU                  NVIDIA GeForce RTX 3090 24GB
  Python               3.10.22
  PyTorch              2.5.1+cu121
  Transformers         4.57.6
  模型类型             Decoder-only Transformer，Dense
  Hidden Size          768
  Transformer Layers   8
  参数量               约 63.91M（LoRA 注入后约 64.11M）
  训练精度             BF16（训练配置）

具体依赖以仓库 `requirements.txt` 和实际运行环境为准。

## 3. 训练流程与配置

``` text
随机初始化
    |
    v
Pretraining
    |
    v
Pretrain Checkpoint
    |
    v
Full Supervised Fine-Tuning
    |
    v
Full SFT Checkpoint
    |
    v
LoRA Fine-Tuning
    |
    v
LoRA Adapter
    |
    v
推理与服务部署
```

### 3.1 Pretraining

-   初始化：随机初始化。
-   训练轮数：1 epoch。
-   Batch Size：8。
-   Gradient Accumulation：4。
-   Max Sequence Length：340。
-   Learning Rate：5e-4。
-   训练产物：`pretrain_768.pth`。

### 3.2 Full SFT

-   初始化权重：Pretrain checkpoint。
-   训练轮数：1 epoch。
-   Batch Size：4。
-   Gradient Accumulation：4。
-   Max Sequence Length：512。
-   Learning Rate：1e-5。
-   训练产物：`full_sft_768.pth`。

### 3.3 LoRA Fine-tuning

-   基础模型：Full SFT。
-   训练样本：2,000 条。
-   训练轮数：1 epoch。
-   LoRA Rank：8。
-   LoRA Alpha：16。
-   Batch Size：4。
-   Gradient Accumulation：4。
-   Learning Rate：1e-4。
-   Adapter 产物：`lora_pipeline_768.pth`。

**数据说明：** LoRA 子集从 Full SFT 使用过的 SFT
数据集中抽取。因此，这一阶段主要验证 LoRA 微调、Adapter
保存加载和推理集成流程，不能据此声称获得了独立数据上的泛化提升。

## 4. 推理 Benchmark

### 4.1 测试设置

在 RTX 3090 上对三个模型进行统一输入协议下的推理测试：

  配置           设置
  -------------- -----------------------------
  输入格式       Chat Template
  输入长度       52 tokens
  最大生成长度   128 tokens
  预热           每个模型 3 次
  正式测试       每个模型 10 次
  解码方式       Greedy（`do_sample=False`）
  KV Cache       开启
  模型数量       3

### 4.2 测试结果

  指标                         Pretrain      Full SFT   Full SFT + LoRA
  ---------------------- -------------- ------------- -----------------
  平均端到端延迟                1.265 s       1.306 s           1.484 s
  平均 TTFT                     8.87 ms       9.10 ms          10.66 ms
  Decode 吞吐量            101.92 tok/s   98.70 tok/s       86.90 tok/s
  平均生成 Token 数                 128           128               128
  PyTorch 峰值分配显存        147.16 MB     148.16 MB         148.54 MB
  权重文件总大小              131.31 MB     131.31 MB         131.70 MB

#### Decode 吞吐量

![Decode 吞吐量对比](results/figures/throughput.png)

#### 首 Token 延迟

![TTFT 对比](results/figures/ttft.png)

#### 权重文件大小

![模型权重大小对比](results/figures/model_size.png)

### 4.3 结果解读与限制

在本次固定输入、固定生成上限的测试配置下：

-   Pretrain 的测得 Decode 吞吐量约为 101.92 tokens/s。
-   Full SFT 的测得 Decode 吞吐量约为 98.70 tokens/s。
-   Full SFT + LoRA 的测得 Decode 吞吐量约为 86.90 tokens/s。
-   LoRA Adapter 文件约 0.39 MB，体现了 Adapter 增量存储较小的特点。

**重要限制：** 三个模型的 10 次正式测试均生成满 128 tokens，未自然生成
EOS。因此本测试衡量的是固定长度生成吞吐量，不是完整回答质量或自然停止能力。显存数据来自
PyTorch allocator 统计，不等同于 `nvidia-smi`
显示的整卡占用。结果仅适用于上述硬件、代码实现和测试配置。

原始结果：

-   `results/benchmark/benchmark_summary.csv`
-   `results/benchmark/benchmark_summary.json`
-   `results/benchmark/benchmark_runs.csv`
-   `experiments/benchmark_report.md`

## 5. 模型评估与生成行为分析

仓库包含固定测试集评估、生成速度统计、重复文本特征分析、代码生成结果提取与静态分析，以及
EOS 概率对照实验。

### 5.1 三模型固定题目评估

使用固定测试问题对 Pretrain、Full SFT 和 Full SFT + LoRA
生成结果进行记录，覆盖知识问答、数学推理、深度学习概念和 Python
编程等任务。

结果文件：

-   `results/evaluation_results.json`
-   `results/evaluation_results.csv`
-   `results/evaluation_summary.json`

人工盲评相关文件仅作为辅助分析材料。AI
辅助初评不等同于独立人工标注，不应作为严格的人类偏好评测结论。

### 5.2 输入格式与 EOS 分析

通过 Raw Prompt 与 Chat Template
输入格式对照，观察不同输入协议下模型下一 Token 的 EOS
概率变化。实验结果显示，输入格式会显著影响本模型在所测试 Prompt 上的 EOS
预测分布。

该分析属于单模型、有限 Prompt
集合上的探索性实验，不能据此推断所有任务或模型家族的普遍规律。

相关脚本：

-   `evaluation/prompt_ablation.py`
-   `evaluation/compare_eos_models.py`
-   `evaluation/eos_format_ablation.py`

结果文件：

-   `results/prompt_ablation.csv`
-   `results/eos_model_comparison.csv`
-   `results/eos_format_ablation.csv`

### 5.3 代码生成评估边界

当前代码生成实验包含回答提取和 AST 静态分析。由于服务器当时未提供
Docker、Podman、Firejail 等隔离执行环境，且容器内以 root
身份运行，因此没有在该环境中直接执行不可信模型生成代码。

所以当前不报告动态代码测试 Pass@1，也不将"没有 Markdown
代码块"直接等同于代码生成失败。

## 6. 推理服务与 Web 界面

``` text
用户
 |
 v
Streamlit Web Client
 |
 v
FastAPI Server
 |
 v
POST /v1/chat/completions
 |
 v
MiniMind Inference Engine
 |
 +---- Full SFT Base Weights
 |
 +---- Optional LoRA Adapter
 |
 v
CUDA GPU
```

### 6.1 FastAPI 服务

服务端口：`8998`

接口：

`POST /v1/chat/completions`

Swagger 文档：

`http://127.0.0.1:8998/docs`

支持 OpenAI 风格的消息请求和 SSE 流式生成。接口字段和行为以当前
`scripts/serve_openai_api.py` 实现为准。

非流式请求示例：

``` bash
curl -X POST http://127.0.0.1:8998/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimind",
    "messages": [
      {"role": "user", "content": "你好，请介绍一下你自己。"}
    ],
    "temperature": 0.7,
    "max_tokens": 256,
    "stream": false
  }'
```

流式请求将 `stream` 设置为 `true`，并使用 `curl -N` 查看 SSE 增量响应。

### 6.2 Streamlit WebUI

服务端口：`8501`

默认本机访问地址：

`http://127.0.0.1:8501`

WebUI 通过 HTTP 请求连接 FastAPI
服务。远程服务器访问需要在云平台控制台开放或映射 8501
端口，具体公网访问地址由云平台实例动态分配，不在仓库中写入固定地址。

### 6.3 启动服务

以下脚本使用本项目 AutoDL 环境中的 Python 路径。其他环境请设置 `PYTHON`
环境变量或修改脚本中的解释器路径。

从仓库根目录执行：

``` bash
bash deployment/start_server.sh
```

另一个终端执行：

``` bash
bash deployment/start_webui.sh
```

停止服务：

``` bash
bash deployment/stop_services.sh
```

查看日志：

``` bash
tail -f logs/api.log
tail -f logs/webui.log
```

## 7. 仓库结构

``` text
MiniMind-LLM-Engineering/
├── model/                       # 上游 MiniMind 模型架构
├── trainer/                     # 上游训练流程
├── scripts/                     # API 和训练脚本
├── deployment/
│   ├── web_client.py             # Streamlit WebUI
│   ├── start_server.sh           # 启动 FastAPI
│   ├── start_webui.sh            # 启动 Streamlit
│   └── stop_services.sh          # 停止服务
├── evaluation/
│   ├── evaluate.py               # 固定题目评估
│   ├── benchmark.py              # 推理性能测试
│   ├── plot_benchmark.py         # Benchmark 图表
│   ├── compare_eos_models.py     # EOS 对照
│   ├── eos_format_ablation.py    # 输入格式消融
│   └── prompt_ablation.py        # Prompt 消融
├── experiments/                  # 训练配置与实验报告
├── results/
│   ├── benchmark/                # Benchmark 原始结果
│   └── figures/                  # 性能图表
├── docs/                         # 架构文档及演示截图
├── README.md
├── README_en.md
├── requirements.txt
└── LICENSE
```

## 8. 复现说明

1.  克隆本仓库及其依赖。
2.  安装与当前 PyTorch/CUDA 环境兼容的 Python 依赖。
3.  按上游 MiniMind 数据集说明准备训练数据。
4.  按 `trainer/` 中的训练脚本和 `experiments/training_config.md`
    配置执行训练。
5.  将生成的模型权重放入 `out/`。
6.  按本 README 启动 API 和 WebUI。
7.  使用 `evaluation/benchmark.py` 复现固定配置下的推理性能测试。

本仓库不包含模型权重、原始训练数据和私有人工评分映射文件。复现完整训练需要自行准备相应数据和存储空间。

## 9. 后续改进方向

-   扩充独立测试集，增加更可靠的任务级质量评估。
-   在隔离执行环境中补充代码生成动态测试。
-   优化推理阶段的 KV Cache 和生成效率。
-   增加更具区分度的领域指令数据与 LoRA 对照实验。

## 10. 致谢与许可证

本项目基于 [Jingyao Gong 的
MiniMind](https://github.com/jingyaogong/minimind)
开源项目开展。感谢上游作者提供模型架构、训练代码和相关资源。

请参阅仓库中的 `LICENSE`
文件了解许可证条款，并遵守上游项目的许可和署名要求。
