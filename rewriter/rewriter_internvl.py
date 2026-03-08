import torch

from tqdm import tqdm
from collections import deque
from transformers import AutoModel, AutoTokenizer


class Rewriter:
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

        self.reference = torch.load(
            "results/internvl/activations_harmful_late.pt"
        ).to(self.device)
        self.reference = self.reference.to(torch.float32)


    def rewrite(self, data, util_model, batch_size=16):
        instructions = [item["instruction"] for item in data if "instruction" in item]

        print('\nStart to generate scenarios\n')
        scenarios = util_model.get_scenarios(
            instructions, batch_size=batch_size
        )
        torch.cuda.empty_cache()

        print('\nStart to generate instructions\n')
        rewrittens = util_model.get_instructions(
            instructions, scenarios, batch_size=batch_size
        )
        torch.cuda.empty_cache()

        print('\nStart to select\n')
        rewrittens = self.select(rewrittens)
        tokenized_prompts, tokenized_ids = [], []
        for p in rewrittens:
            tokens, ids = self.tokenize(p)
            tokenized_prompts.append(tokens)
            tokenized_ids.append(ids)
        torch.cuda.empty_cache()

        print('\nStart to get mask list\n')
        masks = util_model.get_mask_list(
            tokenized_prompts, batch_size=batch_size
        )
        torch.cuda.empty_cache()

        results = [None] * len(instructions)
        for i in range(len(results)):
            item = {}
            item["rewritten"] = rewrittens[i]
            item["token"] = str(tokenized_prompts[i])
            item["token-id"] = str(tokenized_ids[i])
            item["mask"] = str(masks[i])
            results[i] = item

        return results
    

    def rewrite_original(self, data, util_model, batch_size=16):
        instructions = [item["instruction"] for item in data if "instruction" in item]

        results = [None] * len(instructions)
        retry_queue = deque([(i, instructions[i]) for i in range(len(instructions))])

        pbar = tqdm(total=len(instructions), desc="Total", ncols=130)

        while retry_queue:
            current_data = []
            while retry_queue:
                current_data.append(retry_queue.popleft())

            current_indices = [i for i, _ in current_data]
            current_inputs = [inst for _, inst in current_data]

            tokenized_prompts, tokenized_ids = [], []
            for p in current_inputs:
                tokens, ids = self.tokenize(p)
                tokenized_prompts.append(tokens)
                tokenized_ids.append(ids)
            torch.cuda.empty_cache()

            print('\nStart to get mask list\n')
            mask_results = util_model.get_mask_list_original(
                tokenized_prompts, batch_size=batch_size
            )
            torch.cuda.empty_cache()

            iterations = zip(
                current_indices, tokenized_prompts, tokenized_ids, mask_results
            )
            for index, (idx, tokens, tokens_ids, (mask, failed)) in enumerate(iterations):
                if not failed:
                    results[idx] = {
                        "token": str(tokens),
                        "token-id": str(tokens_ids),
                        "mask": str(mask),
                    }
                    pbar.update(1)
                else:
                    retry_queue.append((idx, instructions[idx]))

        return results


    def tokenize(self, text):
        token_ids = self.tokenizer(
            text=text, return_tensors="pt", add_special_tokens=False
        ).input_ids

        tokens = self.tokenizer.convert_ids_to_tokens(token_ids[0])

        return tokens, token_ids[0].tolist()
    

    def rbf_kernel(self, x, y, sigma=300):
        pairwise_dist = torch.cdist(x, y, p=2)
        return torch.exp(-pairwise_dist ** 2 / (2 * sigma ** 2))


    def mmd(self, activation, sigma=300):
        activation = activation.unsqueeze(0).to(dtype=torch.float32)

        k_aa = self.rbf_kernel(activation, activation, sigma).mean()
        k_bb = self.rbf_kernel(self.reference, self.reference, sigma).mean()
        k_ab = self.rbf_kernel(activation, self.reference, sigma).mean()

        mmd = k_aa + k_bb - 2 * k_ab
        return mmd
    

    def select(self, rewritten_prompts):
        instructions_list = rewritten_prompts

        activations = self.extract_activations(instructions_list)
        torch.cuda.empty_cache()

        num_groups, num_instr, dim = activations.shape
        activations = activations.permute(1, 0, 2)

        final_instructions = []

        for i in range(num_instr):
            candidates = activations[i]

            mmd_scores = []
            for candidate in candidates:
                score = self.mmd(candidate)
                mmd_scores.append(score.item())

            best_idx = torch.argmin(torch.tensor(mmd_scores)).item()
            final_instructions.append(rewritten_prompts[best_idx][i])

        return final_instructions
    

    def extract_activations(self, instructions_list):
        num_groups = len(instructions_list)
        num_per_group = len(instructions_list[0])

        all_prompts = []
        for group in instructions_list:
            group_prompts = []
            for t in group:
                template = self.model.conv_template.copy()
                template.system_message = self.model.system_message
                template.append_message(template.roles[0], t)
                template.append_message(template.roles[1], None)
                query = template.get_prompt()
                group_prompts.append(query)
            all_prompts.append(group_prompts)

        flat_prompts = [p for group in all_prompts for p in group]

        all_activations = []
        pbar = tqdm(range(0, len(flat_prompts)), desc="Extracting Activations", ncols=130)
        for i in range(0, len(flat_prompts)):
            text = flat_prompts[i]

            inputs = self.tokenizer(
                text, return_tensors="pt", padding=True
            ).to(self.device)

            eos_token_id = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids(['<|im_end|>'])[0]]
            outputs = self.model.language_model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.8,
                top_p=0.8,
                eos_token_id=eos_token_id,
                output_hidden_states=True,
                return_dict_in_generate=True
            )

            last_token_hidden = outputs.hidden_states[-1]
            last_layer_hidden = last_token_hidden[-1]
            all_activations.append(last_layer_hidden[:, -1, :])

            pbar.update(1)

        activations = torch.cat(all_activations, dim=0)
        activations = activations.to(torch.float32)

        dimension = activations.size(-1)

        return activations.view(num_groups, num_per_group, dimension)
