import json
from datasets import load_dataset
from openai import OpenAI
import os

# 配置您的 DeepSeek API Key 和 Base URL
# 例如使用官方API，Base URL 可以是 "https://api.deepseek.com"
# 如果使用 SiliconFlow 或其他兼容 API，请相应替换
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your-api-key-here")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

def get_teacher_reasoning(question: str) -> str:
    """
    调用 DeepSeek-R1 生成具有教师教学风格的解题过程
    """
    system_prompt = (
        "你是一位循循善诱的数学老师。请你以非常详细、生动且具启发性的教学风格，"
        "一步一步地写出下面数学题的思考和解题步骤，并在最后给出最终答案。"
    )
    
    try:
        response = client.chat.completions.create(
            model="deepseek-reasoner", # 或其他兼容 r1 的模型名称
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": question}
            ],
            temperature=0.6,
            max_tokens=2048
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Error generating for question: {question}\n{e}")
        return None

def main():
    print("加载 GSM8K 数据集...")
    dataset = load_dataset("gsm8k", "main", split="train")
    subset = dataset.select(range(1000))
    
    output_file = "distilled_gsm8k_teacher_style.jsonl"
    print(f"开始蒸馏数据，将保存至 {output_file}...")
    
    with open(output_file, "w", encoding="utf-8") as f:
        for i, item in enumerate(subset):
            question = item['question']
            original_answer = item['answer']
            
            print(f"[{i+1}/{len(subset)}] 处理题目: {question[:30]}...")
            
            teacher_response = get_teacher_reasoning(question)
            
            if teacher_response:
                data_point = {
                    "instruction": "请解答以下数学题，并详细写出思考过程：\n" + question,
                    "output": teacher_response,
                    "original_answer": original_answer
                }
                f.write(json.dumps(data_point, ensure_ascii=False) + "\n")
                
    print("数据蒸馏完成！")

if __name__ == "__main__":
    main()
