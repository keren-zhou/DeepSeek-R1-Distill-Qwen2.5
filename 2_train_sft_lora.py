import os
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

def format_prompts_fn(examples, tokenizer):
    """
    将 jsonl 中的 instruction 和 output 拼接成 Qwen 支持的 Chat 格式
    """
    texts = []
    for instruction, output in zip(examples['instruction'], examples['output']):
        messages = [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": output}
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)
    return texts

def main():
    model_id = "Qwen/Qwen2.5-3B-Instruct"
    data_path = "distilled_gsm8k_teacher_style.jsonl"
    output_dir = "./qwen-3b-gsm8k-teacher-lora"
    
    # 检查数据是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"找不到数据文件 {data_path}，请先运行 1_generate_data.py")
    
    print(f"加载模型和分词器: {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # Qwen2.5 通常使用 eos_token 作为 pad_token
    tokenizer.pad_token = tokenizer.eos_token
    
    # 简单的全量精度或 bfloat16 加载，如果在单卡上内存受限，可以加入 quantization_config
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("加载数据集...")
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    print("配置 LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=5,
        max_steps=100, # 作为一个 Demo，我们仅训练 100 步
        save_steps=50,
        fp16=False,
        bf16=True, # 建议在支持的显卡上使用 bf16
        optim="adamw_torch",
        report_to="none" # 禁用 wandb 等日志以便离线测试
    )
    
    print("初始化 SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        peft_config=lora_config,
        formatting_func=lambda x: format_prompts_fn(x, tokenizer),
        max_seq_length=1024,
        tokenizer=tokenizer,
    )
    
    print("开始训练...")
    trainer.train()
    
    print(f"保存 LoRA 权重到 {output_dir}...")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("训练完成！")

if __name__ == "__main__":
    main()
