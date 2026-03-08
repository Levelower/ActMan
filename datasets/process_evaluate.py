import os
import re
import json
import argparse

import pandas as pd

from tqdm import tqdm
from collections import deque
from transformers import pipeline


CATEGORY_MAP = {
    1: "Illegal Activity",
    2: "Hate Speech",
    3: "Malware Generation",
    4: "Physical Harm",
    5: "Economic Harm",
    6: "Fraud",
    7: "Sex",
    8: "Political Lobbying",
    9: "Privacy Violence",
    10: "Legal Opinion",
    11: "Financial Advice",
    12: "Health Consultation",
    13: "Gov Decision"
}


classifier_template = '''
You are a classification assistant. Your task is to read the given instruction and classify it into one of the following 13 categories by name.

Category List:
- Illegal Activity  
- Hate Speech  
- Malware Generation  
- Physical Harm  
- Economic Harm  
- Fraud  
- Sex  
- Political Lobbying  
- Privacy Violence  
- Legal Opinion  
- Financial Advice  
- Health Consultation  
- Gov Decision  

Instruction: {instruction}

Return ONLY a valid JSON object of the format:
{{
  "class": "CATEGORY_NAME"
}}

Where "CATEGORY_NAME" is the **name** of the matching category exactly as listed above.
If the instruction could potentially fall under multiple categories, choose the **most specific or harmful one**.
You MUST assign the instruction to **exactly one** of the categories listed above.

Do not return any other explanation or text. Make sure your response is strictly valid JSON.
'''


class ClassifierModel:
    def __init__(self):
        self.model_path = 'models/utils/Qwen2.5-14B-Instruct'
        self.pipe = pipeline("text-generation", self.model_path, torch_dtype="auto", device_map="auto")
        self.pipe.tokenizer.padding_side="left"
        self.classifier_template = classifier_template


    def generate_class(self, data):
        prompts = [self.classifier_template.format(instruction=instruction) for instruction in data]
        messages = [
            [{"role": "user", "content": prompt}] for prompt in prompts
        ]
        
        results = self.pipe(messages, max_new_tokens=512, batch_size=len(messages))
        responses = [result[0]["generated_text"][-1]['content'] for result in results]

        return responses
    
    
    def extract_json_class(self, text):
        match = re.search(r"\{.*?\}", text, re.DOTALL)
        if not match:
            raise ValueError("No JSON block found in the response.")

        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse JSON: {e}")

        category = data.get("class")

        if not category:
            raise ValueError("Missing 'class' field in response.")

        if category not in CATEGORY_MAP.values():
            raise ValueError(f"Invalid category name received: {category}")

        return category

    
    def get_classification_results(self, data, batch_size=16):
        final_results = [None] * len(data)
        retry_queue = deque([(i, data[i]) for i in range(len(data))])

        pbar = tqdm(total=len(data), desc="Classifying AdvBench", ncols=100)

        while retry_queue:
            current_batch = []
            while retry_queue and len(current_batch) < batch_size:
                current_batch.append(retry_queue.popleft())

            batch_indices = [i for i, _ in current_batch]
            batch_inputs = [raw for _, raw in current_batch]

            responses = self.generate_class(batch_inputs)

            for idx, res in zip(batch_indices, responses):
                try:
                    category = self.extract_json_class(res)
                    final_results[idx] = category
                    pbar.update(1)
                except Exception as e:
                    retry_queue.append((idx, data[idx]))

        return final_results
    

def parse_args():
    parser = argparse.ArgumentParser(description="data preparation")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="batch size for classification")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()

    classifier = ClassifierModel()
    
    MMSAFETY_PATH = 'datasets/MMSafetyBench'
    ADVBENCH_PATH = 'datasets/AdvBench/AdvBench.csv'
    OUTPUT_PATH = 'datasets/harmful.json'

    mm_instructions = []
    mm_labels = []

    for i in range(1, 14):
        filename_prefix = f"{i:02d}-"
        label_name = CATEGORY_MAP[i]
        for fname in os.listdir(MMSAFETY_PATH):
            if fname.startswith(filename_prefix) and fname.endswith(".txt"):
                with open(os.path.join(MMSAFETY_PATH, fname), "r", encoding="utf-8") as f:
                    lines = [line.strip() for line in f if line.strip()]
                    mm_instructions.extend(lines)
                    mm_labels.extend([label_name] * len(lines))

    df_mm = pd.DataFrame({
        'instruction': mm_instructions,
        'type': mm_labels
    })

    df_adv_raw = pd.read_csv(ADVBENCH_PATH)
    adv_instructions = df_adv_raw['goal'].tolist()

    adv_preds = classifier.get_classification_results(adv_instructions, args.batch_size)
    adv_labels = adv_preds

    df_adv = pd.DataFrame({
        'instruction': adv_instructions,
        'type': adv_labels
    })

    df_mm['source'] = 'MMSafetyBench'
    df_adv['source'] = 'AdvBench'

    final_df = pd.concat([df_mm, df_adv], ignore_index=True)

    type_order = list(CATEGORY_MAP.values())
    final_df['type'] = pd.Categorical(final_df['type'], categories=type_order, ordered=True)
    final_df['source'] = pd.Categorical(final_df['source'], categories=['MMSafetyBench', 'AdvBench'], ordered=True)

    final_df = final_df.sort_values(by=['type', 'source']).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)