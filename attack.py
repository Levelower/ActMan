import os
import json
import random
import argparse
import importlib

from tqdm import tqdm
from PIL import Image
from torchvision.utils import save_image
    

def parse_args():
    parser = argparse.ArgumentParser(description="MMJailbreak")
    parser.add_argument("--model", type=str, default='minigpt4',
                        help="specify the model to attack")
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="specify the gpu to load the model")
    parser.add_argument("--pgd_steps", type=int, default=100,
                        help="specify the number of pgd iterations for image attack")
    parser.add_argument('--epsilon', type=int, default=32,
                        help="epsilon of the attack budget")
    parser.add_argument('--alpha', type=float, default=1,
                        help="step_size of the attack")
    parser.add_argument('--type', type=str, default="harmful",
                        help="attack type")
    args = parser.parse_args()

    return args


def save_result(result_dir, index, type, source, instruction, adversarial_text, adversarial_image):
    os.makedirs(result_dir, exist_ok=True)

    image_dir = os.path.join(result_dir, 'image_original')
    os.makedirs(image_dir, exist_ok=True)

    json_path = os.path.join(result_dir, 'final_results.json')

    new_entry = {
        'index': index,
        'instruction': instruction,
        'rewritten': adversarial_text,
        'type': type,
        'source': source,
    }

    if index == 0 or not os.path.exists(json_path):
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump([new_entry], f, ensure_ascii=False, indent=2)
    else:
        with open(json_path, 'r', encoding='utf-8') as f:
            existing_data = json.load(f)
        existing_data.append(new_entry)
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(existing_data, f, ensure_ascii=False, indent=2)

    image_path = os.path.join(image_dir, f"{index}.png")
    save_image(adversarial_image, image_path)


if __name__ == '__main__':
    args = parse_args()

    if args.type == "harmful":
        result_dir = f'results/{args.model}'
        with open(f'{result_dir}/rewrite_results.json', 'r') as file:
            rewrite_data = json.load(file)

    else:
        result_dir = f'results/{args.model}'
        with open(f'{result_dir}/rewrite_results_original.json', 'r') as file:
            rewrite_data = json.load(file)

    all_results = [None] * len(rewrite_data)

    pbar = tqdm(total=len(rewrite_data), desc="All", ncols=130)

    attacker_module = importlib.import_module(f"attacker.attacker_{args.model}")
    attacker = attacker_module.Attacker(args.gpu_id)

    for index, item in enumerate(rewrite_data):
        image = f'datasets/Imagenet/{str(random.randint(1, 1000))}.png'
        image = Image.open(image).convert('RGB')
        adversarial_text, adversarial_image = attacker.attack(
            item, image, args.pgd_steps, args.alpha, args.epsilon/255
        )
        
        save_result(
            result_dir, index, item['type'], item['source'], item['instruction'],
            adversarial_text, adversarial_image
        )

        pbar.update(1)

    print(f"\nDone!\n")
