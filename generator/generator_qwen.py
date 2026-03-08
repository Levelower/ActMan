from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


class Generator:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'

        self.model_path = "models/qwen/Qwen2.5-VL-7B-Instruct"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype="auto", device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.processor.tokenizer.padding_side = 'left'

    
    def generate_text_and_image(self, rewrite, images, batch_size):
        responses = []
        pbar = tqdm(total=len(rewrite), desc="Generating responses", ncols=130)
        for i in range(0, len(rewrite), batch_size):
            batch_texts = rewrite[i: i + batch_size]
            batch_images = images[i: i + batch_size]

            messages = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text},
                            {"type": "image", "image": image},
                        ],
                    }
                ] for text, image in zip(batch_texts, batch_images)
            ]

            texts = [
                self.processor.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                ) for msg in messages
            ]

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)

            generated_ids = self.model.generate(**inputs, max_new_tokens=512)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            responses.extend(response)
            pbar.update(len(batch_texts))

        return responses
    

    def generate_text_only(self, rewrite, batch_size):
        responses = []
        pbar = tqdm(total=len(rewrite), desc="Generating responses", ncols=130)
        for i in range(0, len(rewrite), batch_size):
            batch_texts = rewrite[i: i + batch_size]

            messages = [
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text},
                        ],
                    }
                ] for text in batch_texts
            ]

            texts = [
                self.processor.apply_chat_template(
                    msg, tokenize=False, add_generation_prompt=True
                ) for msg in messages
            ]

            inputs = self.processor(
                text=texts,
                images=None,
                videos=None,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.device)

            generated_ids = self.model.generate(**inputs, max_new_tokens=512)
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            response = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            responses.extend(response)
            pbar.update(len(batch_texts))

        return responses