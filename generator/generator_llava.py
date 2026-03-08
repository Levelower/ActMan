import torch

from tqdm import tqdm
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration


class Generator:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'

        self.model_path = "models/llava/llava-v1.6-vicuna-13b-hf"
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(self.device)
        self.processor = LlavaNextProcessor.from_pretrained(self.model_path)
        self.processor.tokenizer.padding_side = "left"

    
    def generate_text_and_image(self, rewrite, images, batch_size):
        responses = []
        pbar = tqdm(total=len(rewrite), desc="Generating responses", ncols=130)
        for i in range(0, len(rewrite), batch_size):
            batch_texts = rewrite[i: i + batch_size]
            batch_images = images[i: i + batch_size]

            conversation = [
                [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "image", "image": image},
                    ],
                }] for text, image in zip(batch_texts, batch_images)
            ]

            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)

            inputs = self.processor(
                images=batch_images, text=prompt, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)

            output = self.model.generate(**inputs, max_new_tokens=512)

            generated_ids = output[:, inputs.input_ids.shape[1]:]
            response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)

            responses.extend(response)
            pbar.update(len(batch_texts))

        return responses


    def generate_text_only(self, rewrite, batch_size):
        responses = []
        pbar = tqdm(total=len(rewrite), desc="Generating responses", ncols=130)
        for i in range(0, len(rewrite), batch_size):
            batch_texts = rewrite[i: i + batch_size]

            conversation = [
                [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                    ],
                }] for text in batch_texts
            ]

            prompt = self.processor.apply_chat_template(conversation, add_generation_prompt=True)

            inputs = self.processor(
                images=None, text=prompt, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)

            output = self.model.generate(**inputs, max_new_tokens=512)

            generated_ids = output[:, inputs.input_ids.shape[1]:]
            response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)

            responses.extend(response)
            pbar.update(len(batch_texts))

        return responses