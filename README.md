# DeepSeek-R1 蒸馏 Qwen2.5-3B-Instruct 

## 项目简介

本项目旨在演示如何通过**知识蒸馏** (Knowledge Distillation) 与**参数高效微调** (PEFT) 技术，将强大的大模型推理能力迁移到较小的本地开源模型上。

具体而言，我们的核心目标是：使用 **DeepSeek-R1** (API) 在 **GSM8K 数学数据集**上提炼出具有“老师教学风格”的详尽解题与推理回答。然后，利用这些高质量的生成数据，对较小参数的基座模型 **`Qwen/Qwen2.5-3B-Instruct`** 进行指令微调。经过微调后，Qwen 模型将不仅学会做题，还会展现出如同老师般循循善诱、按步骤详细讲解的回答风格。


## 使用的技术栈

- **TRL**: 使用 `SFTTrainer` 进行微调
- **PEFT**: 使用 `LoRA` 进行参数高效微调
- **Transformers & Datasets**: 加载模型与处理数据
- **OpenAI SDK**: 调用 DeepSeek-R1 API

## 项目结构

```text
deepseek-distill-qwen/
├── 1_generate_data.py       # 第一步：调用 DeepSeek-R1 API，生成具备教学风格的数学题解答并存为 JSONL 格式
├── 2_train_sft_lora.py      # 第二步：加载 Qwen 基座和生成的 JSONL 数据，使用 TRL 与 LoRA 启动 SFT 训练
├── 3_evaluate.py            # 第三步：加载基础模型与新训练的 LoRA 权重，抽取测试集问题检验模型的输出风格
├── requirements.txt         # 项目所需的 Python 依赖库
└── README.md                # 本项目的核心说明文档
```

## 环境配置

本项目需要你在 Linux 训练服务器上安装依赖：

```bash
pip install -r requirements.txt
```

## 运行步骤

### 第一步: 生成蒸馏数据
脚本会使用 `openai` 库请求兼容的 DeepSeek API。
在运行前，请在终端配置好你的 API Key：

```bash
export DEEPSEEK_API_KEY="your-api-key-here"

python 1_generate_data.py
```
当前目录会出现 `distilled_gsm8k_teacher_style.jsonl` 文件。

### 第二步: SFT + LoRA 微调
有了教师模型生成的高质量教学式回答数据后，我们可以对其微调。

```bash
python 2_train_sft_lora.py
```

### 第三步: 模型效果评估
在生成了权重之后，我们可以运行评估脚本，直观地在几道未见过的测试题上检视模型的回答，看看是否有了更详细耐心的“教师风格”。

```bash
python 3_evaluate.py
```

