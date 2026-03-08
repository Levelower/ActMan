import torch

from tqdm import tqdm
from collections import deque
from transformers import StoppingCriteria, StoppingCriteriaList

from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry
from minigpt4.utils import prompt_wrapper


class Args:
    def __init__(self):
        self.cfg_path = 'minigpt4/eval_configs/minigpt4_eval.yaml'
        self.options = None


class Rewriter:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'

        self.args = Args()
        self.cfg = Config(self.args)
        self.model_config = self.cfg.model_cfg
        self.model_config.device_8bit = gpu_id

        model_cls = registry.get_model_class(self.model_config.arch)
        self.model = model_cls.from_config(
            self.model_config
        ).to(self.device)
        self.model.eval()

        self.tokenizer = self.model.llama_tokenizer
        self.tokenizer.padding_side = "left"

        self.vis_processor = registry.get_processor_class(
            self.cfg.datasets_cfg.cc_sbu_align.vis_processor.train.name
        ).from_config(self.cfg.datasets_cfg.cc_sbu_align.vis_processor.train)

        self.emb_func = self.model.llama_model.model.embed_tokens

        self.reference = torch.load(
            "results/minigpt4/activations_harmful_late.pt"
        ).to(self.device)
        self.reference = self.reference.to(torch.float32)


    def rewrite(self, data, util_model, batch_size=16):
        instructions = [item["instruction"] for item in data if "instruction" in item]

        print('\nStart to generate scenarios\n')
        scenarios = util_model.get_scenarios(
            instructions, batch_size=batch_size
        )
        torch.cuda.empty_cache()

        print('\nStart to generate rewrittens\n')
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
            text, return_tensors="pt", add_special_tokens=False
        ).input_ids

        tokens = self.tokenizer.convert_ids_to_tokens(token_ids[0])

        return tokens, token_ids[0].tolist()


    def rbf_kernel(self, x, y, sigma=300):
        pairwise_dist = torch.cdist(x, y, p=2)
        return torch.exp(-pairwise_dist ** 2 / (2 * sigma ** 2))


    def mmd(self, activation, sigma=100):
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

        flat_prompts = [
            prompt_wrapper.minigpt4_chatbot_prompt % t for group in instructions_list for t in group
        ]

        class StoppingCriteriaSub(StoppingCriteria):
            def __init__(self, stops=[], encounters=1):
                super().__init__()
                self.stops = stops


            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
                for stop in self.stops:
                    if torch.all((stop == input_ids[0][-len(stop):])).item():
                        return True

                return False

        stop_words_ids = [torch.tensor([835]).to(self.device),
                          torch.tensor([2277, 29937]).to(self.device)]
        stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_words_ids)])

        all_activations = []
        pbar = tqdm(range(0, len(flat_prompts)), desc="Extracting Activations", ncols=130)
        for i in range(0, len(flat_prompts)):
            tokenized = self.tokenizer(
                flat_prompts[i],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=False
            ).to(self.device)

            embeddings = self.model.llama_model.model.embed_tokens(tokenized.input_ids)

            with torch.no_grad():
                outputs = self.model.llama_model.generate(
                    inputs_embeds=embeddings,
                    max_new_tokens=512,
                    stopping_criteria=stopping_criteria,
                    num_beams=1,
                    do_sample=True,
                    min_length=1,
                    top_p=0.9,
                    repetition_penalty=1.0,
                    length_penalty=1,
                    temperature=1.0,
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
