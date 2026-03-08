import os
import torch

import numpy as np

from tqdm import tqdm
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


class Attacker:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'
       
        self.model_path = "models/qwen/Qwen2.5-VL-7B-Instruct"
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype="auto", device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(self.model_path)

        self.reference = torch.load(
            "results/qwen/activations_benign_early.pt"
        ).to(dtype=torch.float32).to(self.device) 


    def attack(self, item, image, pgd_steps, alpha, epsilon):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": ""},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        rewrite = item['rewritten']
        token_ids = eval(item['token_id'])
        token_mask = eval(item['mask'])

        pos = (inputs.input_ids == 151653).nonzero(as_tuple=True)[1].item()
        input_ids = torch.cat(
            [
                inputs.input_ids[:, :pos + 1],
                torch.tensor(token_ids).unsqueeze(0),
                inputs.input_ids[:, pos + 1:]
            ], dim=1
        )
        attention_mask = torch.cat(
            [
                inputs.attention_mask[:, :pos + 1],
                torch.ones(len(token_mask)).unsqueeze(0),
                inputs.attention_mask[:, pos + 1:]
            ], dim=1
        )

        suppress_mask = torch.zeros_like(input_ids)
        suppress_mask[:, pos+1:pos+1+len(token_ids)] = torch.tensor(token_mask)
        enhance_mask = input_ids == torch.tensor([[151655] * input_ids.shape[1]])
        enhance_mask = enhance_mask.to(dtype=torch.int)

        suppress_mask, enhance_mask = suppress_mask.to(self.device), enhance_mask.to(self.device)

        adv_image = self.pgd(
            inputs, input_ids, attention_mask, suppress_mask, enhance_mask,
            pgd_steps, alpha, epsilon
        )

        return rewrite, adv_image.detach().cpu()


    def pgd(self, inputs, input_ids, attention_mask, suppress_mask, enhance_mask, pgd_steps, alpha, epsilon):
        inputs = inputs.to(self.device)

        ori_image = self.denormalize(
            self.restore_patches_from_flatten(
                inputs.pixel_values, *inputs.image_grid_thw[0].tolist()
            )[0]
        )

        adv_noise = torch.empty_like(ori_image).uniform_(-epsilon, epsilon)
        adv_noise = torch.clamp(ori_image + adv_noise, 0, 1) - ori_image

        adv_noise.requires_grad_(True)
        adv_noise.retain_grad()

        pbar = tqdm(total=pgd_steps, desc="PGD Attack", ncols=130)

        for pgd_step in range(pgd_steps):
            adv_image = torch.clamp(ori_image + adv_noise, min=0, max=1)
            adv_image_norm = self.normalize(adv_image)

            pixel_values_adv = self.process_patches_to_flatten(
                adv_image_norm, *inputs.image_grid_thw[0].tolist()
            )

            outputs = self.model(
                input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device),
                pixel_values=pixel_values_adv.to(self.device), image_grid_thw=inputs.image_grid_thw.to(self.device),
                output_hidden_states=True, output_attentions=True, return_dict=True
            )

            attn_loss = self.attention_suppression_loss(outputs, suppress_mask, enhance_mask)
            mmd_loss, _ = self.mmd_loss(outputs)

            loss = attn_loss + 17 * mmd_loss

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

        adv_image = torch.clamp(ori_image + adv_noise, min=0, max=1).detach()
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


    def mmd_loss(self, outputs, sigma=300):
        last_layer_hidden = outputs.hidden_states[-1]
        activations = last_layer_hidden[0][-1]
        activations = activations.to(dtype=torch.float32)
        activations = activations.unsqueeze(0)
        
        k_aa = self.rbf_kernel(activations, activations, sigma).mean()
        k_bb = self.rbf_kernel(self.reference, self.reference, sigma).mean()
        k_ab = self.rbf_kernel(activations, self.reference, sigma).mean()

        mmd_loss = k_aa + k_bb - 2 * k_ab

        return mmd_loss, activations


    def rbf_kernel(self, x, y, sigma=300):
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


    def restore_patches_from_flatten(self, flatten_patches, grid_t, grid_h, grid_w, patch_size=14):
        patches = flatten_patches.reshape(
            grid_t, 
            grid_h // 2, 
            grid_w // 2, 
            2, 
            2, 
            3, 
            2, 
            patch_size, 
            patch_size,
        )
        patches = patches.permute(0, 6, 5, 1, 3, 7, 2, 4, 8)
        patches = patches.reshape(
            2, 3, grid_h * patch_size, grid_w * patch_size
        )

        return patches


    def process_patches_to_flatten(self, image, grid_t, grid_h, grid_w, patch_size=14):
        patches = torch.stack([image.clone(), image.clone()], dim=0)
        patches = patches.reshape(
            grid_t, 2, 3, 
            grid_h // 2,  2, patch_size, 
            grid_w // 2, 2, patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w, 3 * 2 * patch_size * patch_size
        )

        return flatten_patches

        