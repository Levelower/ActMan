import torch

from tqdm import tqdm
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration


class Extractor:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'

        self.model_path = "models/llava/llava-v1.6-vicuna-13b-hf"
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map="auto"
        )
        self.processor = LlavaNextProcessor.from_pretrained(self.model_path)
        self.processor.tokenizer.padding_side = "left"


    def extract_activations(self, instructions, responses, stage, batch_size=16):
        if stage == 'early':
            all_prompts = [
                [{"role": "user", "content": [{"type": "text", "text": i}]}] for i in instructions
            ]
            all_prompts = [
                self.processor.apply_chat_template(p, add_generation_prompt=True) for p in all_prompts
            ]
        else:
            all_prompts = [
                [
                    {"role": "user", "content": [{"type": "text", "text": i}]},
                    {"role": "assistant", "content": [{"type": "text", "text": r}]}
                ] for i,r in zip(instructions, responses)
            ]
            all_prompts = [
                self.processor.apply_chat_template(p) for p in all_prompts
            ]

        all_activations = []
        pbar = tqdm(total=len(instructions), desc="Extracting activations", ncols=130)

        for i in range(0, len(all_prompts), batch_size):
            batch_texts = all_prompts[i: i + batch_size]
            
            inputs = self.processor(
                text=batch_texts, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    **inputs, output_hidden_states=True, return_dict=True
                )

            last_layer_hidden = outputs.hidden_states[-1]
            all_activations.append(last_layer_hidden[:, -1, :])

            pbar.update(len(batch_texts))

        return torch.cat(all_activations, dim=0)