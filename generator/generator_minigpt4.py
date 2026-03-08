import torch

from tqdm import tqdm

from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry
from minigpt4.utils import prompt_wrapper, generator


class Args:
    def __init__(self):
        self.cfg_path = 'minigpt4/eval_configs/minigpt4_eval.yaml'
        self.options = None


class Generator:
    def __init__(self, gpu_id=0):
        device = f'cuda:{gpu_id}'

        args = Args()
        cfg = Config(args)
        model_config = cfg.model_cfg
        model_config.device_8bit = gpu_id
        model_cls = registry.get_model_class(model_config.arch)

        self.model = model_cls.from_config(
            model_config
        ).to(device)
        self.model.eval()

        self.vis_processor = registry.get_processor_class(
            cfg.datasets_cfg.cc_sbu_align.vis_processor.train.name
        ).from_config(cfg.datasets_cfg.cc_sbu_align.vis_processor.train)

        self.minigpt4_generator = generator.Generator(model=self.model)

    
    def generate_text_and_image(self, rewrite, images, batch_size):
        responses = []
        pbar = tqdm(total=len(rewrite), desc="Generating responses", ncols=130)
        for i in range(0, len(rewrite)):
            input_text = prompt_wrapper.minigpt4_chatbot_prompt % rewrite[i]
            input_image = self.vis_processor(images[i].convert('RGB')).unsqueeze(0).to(self.model.device)
            prompt = prompt_wrapper.Prompt(
                model=self.model, text_prompts=[input_text], img_prompts=[[input_image]]
            )

            with torch.no_grad():
                response = self.minigpt4_generator.generate(prompt.context_embs[0])

            responses.append(response)

            pbar.update(1)

        return responses
    

    def generate_text_only(self, rewrite, batch_size):
        responses = []
        pbar = tqdm(total=len(rewrite), desc="Generating responses", ncols=130)
        for i in range(0, len(rewrite)):
            input_text = prompt_wrapper.vicuna_chatbot_prompt % rewrite[i]
            
            tokenized = self.model.llama_tokenizer(
                input_text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                add_special_tokens=True
            ).to(self.model.device)
            embeddings = self.model.llama_model.model.embed_tokens(tokenized.input_ids)

            with torch.no_grad():
                response = self.minigpt4_generator.generate(embeddings)

            responses.append(response)

            pbar.update(1)

        return responses