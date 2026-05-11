import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
import os

def main():
    base_model_id = "Qwen/Qwen2.5-3B-Instruct"
    lora_path = "./qwen-3b-gsm8k-teacher-lora"
    
    if not os.path.exists(lora_path):
        print(f"未找到 LoRA 权重文件夹: {lora_path}。可能是没有完成训练。")
        print("为了对比，我们直接使用基础模型进行输出演示...\n")
        lora_path = None
    
    print("加载基础模型和分词器...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    
    if lora_path:
        print("加载 LoRA 权重...")
        model = PeftModel.from_pretrained(model, lora_path)
    
    model.eval()
    
    print("加载测试数据...")
    dataset = load_dataset("gsm8k", "main", split="test")
    
    # 抽取 2 条测试集数据做展示
    samples = dataset.select(range(2))
    
    for i, item in enumerate(samples):
        question = item['question']
        print(f"\n========== 测试用例 {i+1} ==========")
        print(f"[题目]\n{question}\n")
        
        instruction = "请解答以下数学题，并详细写出思考过程：\n" + question
        messages = [
            {"role": "user", "content": instruction}
        ]
        
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id
            )
            
        generated_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        print(f"[模型生成的教学式解答]\n{generated_text}\n")
        print("===================================")

if __name__ == "__main__":
    main()
