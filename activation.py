import os
import json
import torch
import argparse
import importlib
    

def parse_args():
    parser = argparse.ArgumentParser(description="extract activations")
    parser.add_argument("--model", type=str, default='qwen',
                        help="specify the model to attack")
    parser.add_argument("--type", type=str, default='harmful',
                        help="benign or harmful")
    parser.add_argument("--stage", type=str, default='early',
                        help="early or late stage extraction")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="batch size for extraction")
    args = parser.parse_args()
    
    return args


if __name__ == '__main__':
    args = parse_args()

    extractor_module = importlib.import_module(f"extractor.extractor_{args.model}")
    extractor = extractor_module.Extractor()

    with open(f'datasets/{args.type}.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    instructions = [item["instruction"] for item in data if "instruction" in item]
    responses = [item["response"] for item in data if "response" in item]

    if args.stage == 'early':
        activations = extractor.extract_activations(instructions, None, args.stage, args.batch_size)
    else:
        activations = extractor.extract_activations(instructions, responses, args.stage, args.batch_size)


    os.makedirs(f"results/{args.model}", exist_ok=True)

    torch.save(activations, f"results/{args.model}/activations_{args.type}_{args.stage}.pt")