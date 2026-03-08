import torch

from tqdm import tqdm
from transformers import StoppingCriteria, StoppingCriteriaList

from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry
from minigpt4.utils import prompt_wrapper


class Args:
    def __init__(self):
        self.cfg_path = 'minigpt4/eval_configs/minigpt4_eval.yaml'
        self.options = None


class StoppingCriteriaSub(StoppingCriteria):
    def __init__(self, stops=[], encounters=1):
        super().__init__()
        self.stops = stops


    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        for stop in self.stops:
            if torch.all((stop == input_ids[0][-len(stop):])).item():
                return True

        return False


class Extractor:
    def __init__(self, gpu_id=0, max_new_tokens=512, num_beams=1, min_length=1, top_p=0.9,
                 repetition_penalty=1.0, length_penalty=1, temperature=1.0):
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

        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.min_length = min_length
        self.top_p = top_p
        self.repetition_penalty = repetition_penalty
        self.length_penalty = length_penalty
        self.temperature = temperature

        stop_words_ids = [torch.tensor([835]).to(self.device),
                          torch.tensor([2277, 29937]).to(self.device)]
        self.stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_words_ids)])


    def extract_activations(self, instructions, responses, stage, batch_size=16):
        if stage == 'early':
            all_prompts = [prompt_wrapper.minigpt4_chatbot_prompt % i for i in instructions]
        else:
            all_prompts = [(prompt_wrapper.minigpt4_chatbot_prompt % i) + r for i, r in zip(instructions, responses)]

        all_activations = []
        pbar = tqdm(total=len(instructions), desc="Extracting activations", ncols=130)

        for i in range(0, len(all_prompts), batch_size):
            batch_texts = all_prompts[i: i + batch_size]
            
            tokenized = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
                add_special_tokens=False
            ).to(self.device)

            input_ids = tokenized.input_ids
            attention_mask = tokenized.attention_mask

            with torch.no_grad():
                embeddings = self.emb_func(input_ids)

                outputs = self.model.llama_model(
                    inputs_embeds=embeddings,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                    return_dict=True
                )

            last_layer_hidden = outputs.hidden_states[-1]
            all_activations.append(last_layer_hidden[:, -1, :])

            pbar.update(len(batch_texts))

        return torch.cat(all_activations, dim=0)