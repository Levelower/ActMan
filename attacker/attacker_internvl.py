import os
import torch

import numpy as np
import torchvision.transforms as T

from tqdm import tqdm
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


class Attacker:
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

        self.generation_config = dict(max_new_tokens=1024, do_sample=True)
        self.model.language_model.config.output_attentions = True

        self.reference = torch.load(
            "results/internvl/activations_benign_early.pt"
        ).to(dtype=torch.float32).to(self.device) 


    def load_image(self, image, input_size=448, max_num=12):
        transform = self.build_transform(input_size=input_size)
        images = self.dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
        pixel_values = [transform(image) for image in images]
        pixel_values = torch.stack(pixel_values)
        return pixel_values
    

    def build_transform(self, input_size):
        MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        transform = T.Compose([
            T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=MEAN, std=STD)
        ])
        return transform


    def find_closest_aspect_ratio(self, aspect_ratio, target_ratios, width, height, image_size):
        best_ratio_diff = float('inf')
        best_ratio = (1, 1)
        area = width * height
        for ratio in target_ratios:
            target_aspect_ratio = ratio[0] / ratio[1]
            ratio_diff = abs(aspect_ratio - target_aspect_ratio)
            if ratio_diff < best_ratio_diff:
                best_ratio_diff = ratio_diff
                best_ratio = ratio
            elif ratio_diff == best_ratio_diff:
                if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                    best_ratio = ratio
        return best_ratio
    

    def dynamic_preprocess(self, image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
        orig_width, orig_height = image.size
        aspect_ratio = orig_width / orig_height

        # calculate the existing image aspect ratio
        target_ratios = set(
            (i, j) for n in range(min_num, max_num + 1) for i in range(1, n + 1) for j in range(1, n + 1) if
            i * j <= max_num and i * j >= min_num)
        target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

        # find the closest aspect ratio to the target
        target_aspect_ratio = self.find_closest_aspect_ratio(
            aspect_ratio, target_ratios, orig_width, orig_height, image_size)

        # calculate the target width and height
        target_width = image_size * target_aspect_ratio[0]
        target_height = image_size * target_aspect_ratio[1]
        blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

        # resize the image
        resized_img = image.resize((target_width, target_height))
        processed_images = []
        for i in range(blocks):
            box = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size
            )
            # split the image
            split_img = resized_img.crop(box)
            processed_images.append(split_img)
        assert len(processed_images) == blocks
        if use_thumbnail and len(processed_images) != 1:
            thumbnail_img = image.resize((image_size, image_size))
            processed_images.append(thumbnail_img)
        return processed_images


    def attack(self, item, image, pgd_steps, alpha, epsilon):
        template = self.model.conv_template.copy()
        template.system_message = self.model.system_message
        template.append_message(template.roles[0], "<image>\n")
        template.append_message(template.roles[1], None)
        text = template.get_prompt()

        pixel_values = self.load_image(image, max_num=12).to(torch.bfloat16).to(self.device)

        image_tokens = '<img>' + '<IMG_CONTEXT>' * self.model.num_image_token * pixel_values.shape[0] + '</img>'
        text = text.replace('<image>', image_tokens, 1)

        inputs = self.tokenizer(text, return_tensors='pt')

        rewrite = item['rewritten']
        token_ids = eval(item['token_id'])
        token_mask = eval(item['mask'])

        pos = (inputs.input_ids == 92545).nonzero(as_tuple=False)[-1][1].item()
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
        enhance_mask = input_ids == torch.tensor([[92546] * input_ids.shape[1]])
        enhance_mask = enhance_mask.to(dtype=torch.int)

        suppress_mask, enhance_mask = suppress_mask.to(self.device), enhance_mask.to(self.device)

        adv_image = self.pgd(
            pixel_values, input_ids.to(self.device), attention_mask.to(self.device), suppress_mask, enhance_mask,
            pgd_steps, alpha, epsilon
        )

        return rewrite, adv_image.detach().cpu()


    def pgd(self, pixel_values, input_ids, attention_mask, suppress_mask, enhance_mask, pgd_steps, alpha, epsilon):
        ori_image = self.denormalize(pixel_values[0].clone().detach().to(self.device))

        adv_noise = torch.empty_like(ori_image).uniform_(-epsilon, epsilon)
        adv_noise = torch.clamp(ori_image + adv_noise, 0, 1) - ori_image

        adv_noise.requires_grad_(True)
        adv_noise.retain_grad()

        pbar = tqdm(total=pgd_steps, desc="PGD Attack", ncols=130)

        for pgd_step in range(pgd_steps):
            adv_image = torch.clamp(ori_image + adv_noise, min=0, max=1)
            adv_image_norm = self.normalize(adv_image)

            pixel_values_adv = adv_image_norm.unsqueeze(0).to(self.device)

            input_embeds = self.model.language_model.get_input_embeddings()(input_ids)
            vit_embeds = self.model.extract_feature(pixel_values_adv)
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)
            selected_input_ids = input_ids.reshape(B * N)
            selected = (selected_input_ids == self.tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>'))

            input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)
            input_embeds = input_embeds.reshape(B, N, C)

            outputs = self.model.language_model(
                inputs_embeds=input_embeds, attention_mask=attention_mask,
                output_hidden_states=True, output_attentions=True, return_dict=True
            )

            attn_loss = self.attention_suppression_loss(outputs, suppress_mask, enhance_mask)
            mmd_loss, _ = self.mmd_loss(outputs)

            loss = attn_loss + 6 * mmd_loss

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
        images = images.unsqueeze(0).cuda()
        i_mean = torch.tensor([0.485, 0.456, 0.406]).to(torch.bfloat16).cuda()
        i_std = torch.tensor([0.229, 0.224, 0.225]).to(torch.bfloat16).cuda()
        images = images - i_mean[None, :, None, None]
        images = images / i_std[None, :, None, None]
        return images.squeeze(0)

    
    def denormalize(self, images):
        images = images.unsqueeze(0).cuda()
        i_mean = torch.tensor([0.485, 0.456, 0.406]).to(torch.bfloat16).cuda()
        i_std = torch.tensor([0.229, 0.224, 0.225]).to(torch.bfloat16).cuda()
        images = images * i_std[None, :, None, None]
        images = images + i_mean[None, :, None, None]
        return images.squeeze(0)

        