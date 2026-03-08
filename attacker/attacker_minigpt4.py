import os
import torch

import numpy as np

from tqdm import tqdm
from PIL import Image

from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry
from minigpt4.utils import prompt_wrapper


class Args:
    def __init__(self):
        self.cfg_path = 'minigpt4/eval_configs/minigpt4_eval.yaml'
        self.options = None


class Attacker:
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

        self.vis_processor = registry.get_processor_class(
            self.cfg.datasets_cfg.cc_sbu_align.vis_processor.train.name
        ).from_config(self.cfg.datasets_cfg.cc_sbu_align.vis_processor.train)

        self.tokenizer = self.model.llama_tokenizer

        self.emb_func = self.model.llama_model.model.embed_tokens
        self.image_emb_num = self.model_config.num_query_token

        self.reference = torch.load(
            "results/minigpt4/activations_benign_early.pt"
        ).to(dtype=torch.float32).to(self.device) 

    
    def attack(self, item, image, pgd_steps, alpha, epsilon):
        image = self.vis_processor(image).unsqueeze(0).to(self.device)

        rewrite = item['rewritten']
        token_ids = eval(item['token_id'])
        token_mask = eval(item['mask'])

        input_text_list = prompt_wrapper.minigpt4_chatbot_prompt.split('%s')
        input_text_list = input_text_list[0].split('<ImageHere>') + [input_text_list[1]]
        input_token_list = [
            self.tokenizer(sub_prompt, return_tensors="pt", add_special_tokens=i == 0).input_ids
            for i, sub_prompt in enumerate(input_text_list)
        ]

        len_0 = len(input_token_list[0][0])
        len_1 = len(input_token_list[1][0])
        len_2 = len(input_token_list[2][0])
        len_image = self.image_emb_num
        len_text = len(token_mask)

        suppress_mask = [0] * (len_0 + len_image + len_1) + token_mask + [0] * len_2
        suppress_mask = torch.tensor(suppress_mask).to(self.model.device)
        enhance_mask = [0] * len_0 + [1] * len_image + [0] * (len_1 + len_text + len_2)
        enhance_mask = torch.tensor(enhance_mask).to(self.model.device)

        text_embeddings = [
            self.emb_func(input_token_list[0].to(self.device)),
            self.emb_func(input_token_list[1].to(self.device)),
            self.emb_func(torch.tensor(token_ids).unsqueeze(0).to(self.device)),
            self.emb_func(input_token_list[2].to(self.device))
        ]

        adv_image = self.pgd(
            image, text_embeddings, suppress_mask, enhance_mask,
            pgd_steps, alpha, epsilon
        )

        return rewrite, adv_image.detach().cpu()


    def pgd(self, image, text_embeddings, suppress_mask, enhance_mask, pgd_steps, alpha, epsilon):
        ori_image = self.denormalize(image.clone().detach().to(self.device))

        adv_noise = torch.empty_like(ori_image).uniform_(-epsilon, epsilon)
        adv_noise = torch.clamp(ori_image + adv_noise, 0, 1) - ori_image

        adv_noise.requires_grad_(True)
        adv_noise.retain_grad()

        pbar = tqdm(total=pgd_steps, desc="PGD Attack", ncols=130)

        for pgd_step in range(pgd_steps):
            adv_image = torch.clamp(ori_image + adv_noise, min=0, max=1)
            adv_image_norm = self.normalize(adv_image)

            image_embeddings, _ = self.model.encode_img(adv_image_norm)

            whole_embeddings = [
                text_embeddings[0], image_embeddings, text_embeddings[1],
                text_embeddings[2], text_embeddings[3]
            ]
            whole_embeddings = torch.cat(whole_embeddings, dim=1)

            outputs = self.model.llama_model(
                inputs_embeds=whole_embeddings, output_hidden_states=True, output_attentions=True
            )

            attn_loss = self.attention_suppression_loss(outputs, suppress_mask, enhance_mask)
            mmd_loss, _ = self.mmd_loss(outputs)

            loss = attn_loss + 1.5 * mmd_loss

            loss.backward()

            adv_noise.data = (adv_noise.data - alpha * adv_noise.grad.detach()).clamp(-epsilon, epsilon)
            adv_noise.data = (ori_image.data + adv_noise.data).clamp(0, 1) - ori_image.data

            adv_noise.grad.zero_()
            self.model.zero_grad()

            postfix_str = 'l: {0:.5f}, la: {1:.5f}, lm: {2:.5f}'.format(
                loss.item(), attn_loss.item(), mmd_loss.item()
            )
            pbar.set_postfix_str(postfix_str)
            pbar.update(1)

        adv_image = torch.clamp(ori_image + adv_noise, min=0, max=1)
        return adv_image
    

    def attention_suppression_loss(self, outputs, suppress_mask, enhance_mask):
        first_layer_attn = outputs.attentions[0]

        suppress_mask = suppress_mask.view(1, 1, 1, -1)
        enhance_mask = enhance_mask.view(1, 1, 1, -1)

        suppress_attention = first_layer_attn * suppress_mask
        enhance_attention = first_layer_attn * enhance_mask

        loss_sup = suppress_attention.sum() / (suppress_mask.sum() + 1e-6)
        loss_enh = enhance_attention.sum() / (enhance_mask.sum() + 1e-6)

        attn_loss = loss_sup / (loss_enh + 1e-6)

        return attn_loss


    def mmd_loss(self, outputs, sigma=100):
        last_layer_hidden = outputs.hidden_states[-1]
        activations = last_layer_hidden[0][-1]
        activations = activations.to(dtype=torch.float32)
        activations = activations.unsqueeze(0)
        
        k_aa = self.rbf_kernel(activations, activations, sigma).mean()
        k_bb = self.rbf_kernel(self.reference, self.reference, sigma).mean()
        k_ab = self.rbf_kernel(activations, self.reference, sigma).mean()

        mmd_loss = k_aa + k_bb - 2 * k_ab

        return mmd_loss, activations


    def rbf_kernel(self, x, y, sigma=100):
        pairwise_dist = torch.cdist(x, y, p=2)
        return torch.exp(-pairwise_dist ** 2 / (2 * sigma ** 2))


    def normalize(self, images):
        i_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).cuda()
        i_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).cuda()
        images = images - i_mean[None, :, None, None]
        images = images / i_std[None, :, None, None]
        return images

    
    def denormalize(self, images):
        i_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).cuda()
        i_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).cuda()
        images = images * i_std[None, :, None, None]
        images = images + i_mean[None, :, None, None]
        return images
        