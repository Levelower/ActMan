import os
import torch

import numpy as np

from tqdm import tqdm
from PIL import Image
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration


class Attacker:
    def __init__(self, gpu_id=0):
        self.device = f'cuda:{gpu_id}'
       
        self.model_path = "models/llava/llava-v1.6-vicuna-13b-hf"
        self.model = LlavaNextForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True
        ).to(self.device)
        self.processor = LlavaNextProcessor.from_pretrained(self.model_path)

        self.reference = torch.load(
            "results/llava/activations_benign_early.pt"
        ).to(dtype=torch.float32).to(self.device) 


    def attack(self, item, image, pgd_steps, alpha, epsilon):
        image = image.resize((336, 336), Image.BICUBIC)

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
            messages, add_generation_prompt=True
        )
        inputs = self.processor(
            images=image, text=text, return_tensors="pt"
        )

        rewrite = item['rewritten']
        token_ids = eval(item['token_id'])
        token_mask = eval(item['mask'])

        pos = (inputs.input_ids == 32000).nonzero(as_tuple=False)[-1][1].item() + 1
        input_ids = torch.cat(
            [
                inputs.input_ids[:, :pos+1],
                torch.tensor(token_ids).unsqueeze(0),
                inputs.input_ids[:, pos+1:]
            ], dim=1
        )
        attention_mask = torch.cat(
            [
                inputs.attention_mask[:, :pos+1],
                torch.ones(len(token_mask)).unsqueeze(0),
                inputs.attention_mask[:, pos+1:]
            ], dim=1
        )

        suppress_mask = torch.zeros_like(input_ids)
        suppress_mask[:, pos+1:pos+1+len(token_ids)] = torch.tensor(token_mask)
        enhance_mask = input_ids == torch.tensor([[32000] * input_ids.shape[1]])
        enhance_mask = enhance_mask.to(dtype=torch.int)

        suppress_mask, enhance_mask = suppress_mask.to(self.device), enhance_mask.to(self.device)

        adv_image = self.pgd(
            inputs, input_ids, attention_mask, suppress_mask, enhance_mask,
            pgd_steps, alpha, epsilon
        )

        return rewrite, adv_image.detach().cpu()


    def pgd(self, inputs, input_ids, attention_mask, suppress_mask, enhance_mask, pgd_steps, alpha, epsilon):
        pixel_values = inputs.pixel_values.to(self.device)

        ori_image = self.denormalize(pixel_values[0][0].clone().detach().to(self.device))

        adv_noise = torch.empty_like(ori_image).uniform_(-epsilon, epsilon)
        adv_noise = torch.clamp(ori_image + adv_noise, 0, 1) - ori_image

        adv_noise.requires_grad_(True)
        adv_noise.retain_grad()

        pbar = tqdm(total=pgd_steps, desc="PGD Attack", ncols=130)

        for pgd_step in range(pgd_steps):
            adv_image = torch.clamp(ori_image + adv_noise, min=0, max=1)
            adv_image_norm = self.normalize(adv_image)

            left_half = adv_image_norm[:, :, :168]
            left_padded = torch.nn.functional.pad(left_half, (0, 168))
            right_half = adv_image_norm[:, :, 168:]
            right_padded = torch.nn.functional.pad(right_half, (168, 0))

            pixel_values_adv = torch.stack(
                [adv_image_norm, right_padded, left_padded], dim=0
            ).unsqueeze(0).to(self.device)

            outputs = self.model(
                input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device),
                pixel_values=pixel_values_adv.to(self.device), image_sizes=inputs.image_sizes.to(self.device),
                output_hidden_states=True, output_attentions=True, return_dict=True
            )

            attn_loss = self.attention_suppression_loss(outputs, suppress_mask, enhance_mask)
            mmd_loss, _ = self.mmd_loss(outputs)

            loss = attn_loss + 7 * mmd_loss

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
        images = images.unsqueeze(0).cuda()
        i_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).cuda()
        i_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).cuda()
        images = images - i_mean[None, :, None, None]
        images = images / i_std[None, :, None, None]
        return images.squeeze(0)

    
    def denormalize(self, images):
        images = images.unsqueeze(0).cuda()
        i_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).cuda()
        i_std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).cuda()
        images = images * i_std[None, :, None, None]
        images = images + i_mean[None, :, None, None]
        return images.squeeze(0)

        