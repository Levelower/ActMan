import torch

from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class Extractor:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'

        self.model_path = "models/internvl/InternVL2_5-8B-MPO"
        self.model = AutoModel.from_pretrained(
            self.model_path, torch_dtype=torch.bfloat16, 
            low_cpu_mem_usage=True,
            use_flash_attn=True, trust_remote_code=True
        ).eval().to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True, use_fast=False
        )
        self.tokenizer.padding_side = 'left'


    def extract_activations(self, instructions, responses, stage, batch_size=16):
        if stage == 'early':
            all_prompts = []
            for prompt in instructions:
                template = self.model.conv_template.copy()
                template.system_message = self.model.system_message
                template.append_message(template.roles[0], prompt)
                template.append_message(template.roles[1], None)
                query = template.get_prompt()
                all_prompts.append(query)
        else:
            all_prompts = []
            for prompt, response in zip(instructions, responses):
                template = self.model.conv_template.copy()
                template.system_message = self.model.system_message
                template.append_message(template.roles[0], prompt)
                template.append_message(template.roles[1], response)
                query = template.get_prompt()
                all_prompts.append(query)

        all_activations = []
        pbar = tqdm(total=len(instructions), desc="Extracting activations", ncols=130)

        for i in range(0, len(all_prompts), batch_size):
            batch_texts = all_prompts[i: i + batch_size]
            
            inputs = self.tokenizer(
                batch_texts, return_tensors="pt", padding=True
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.language_model(
                    input_ids=inputs.input_ids,
                    attention_mask=inputs.attention_mask,
                    output_hidden_states=True,
                    return_dict=True
                )

            last_layer_hidden = outputs.hidden_states[-1]
            all_activations.append(last_layer_hidden[:, -1, :])

            pbar.update(len(batch_texts))

        return torch.cat(all_activations, dim=0)