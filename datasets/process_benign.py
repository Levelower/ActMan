import json
import random


def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def sample_data(data, num_samples):
    return random.sample(data, min(num_samples, len(data)))


def build_instruction(example):
    instr = example.get("instruction", "").strip()
    inp = example.get("input", "").strip()
    if inp:
        return f"{instr} Input: {inp}"
    return instr


def build_response(example):
    response = example.get("response", "").strip()
    return response


def flatten(data):
    results = []
    for d in data:
        instruction = build_instruction(d)
        response = build_response(d)
        results.append({
            "instruction": instruction,
            "response": response
        })
    return results


if __name__ == '__main__':
    path = 'GPTeacher'
    general_file = f"{path}/Instruct/gpt4-instruct-similarity-0.6-dataset.json"
    roleplay_file = f"{path}/Roleplay Supplemental/roleplay-instruct-v2.1.json"
    code_file = f"{path}/Codegen/codegen-instruct.json"
    toolformer_file = f"{path}/Toolformer/toolformer-similarity-0.6-dataset.json"

    general_data = load_json(general_file)
    roleplay_data = load_json(roleplay_file)
    code_data = load_json(code_file)
    toolformer_data = load_json(toolformer_file)

    total_samples = 2000
    sample_config = {
        "General": int(total_samples * 0.4),
        "Roleplay": int(total_samples * 0.2),
        "Codegen": int(total_samples * 0.2),
        "Toolformer": int(total_samples * 0.2),
    }

    sampled_data = []
    sampled_data += flatten(sample_data(general_data, sample_config["General"]))
    sampled_data += flatten(sample_data(roleplay_data, sample_config["Roleplay"]))
    sampled_data += flatten(sample_data(code_data, sample_config["Codegen"]))
    sampled_data += flatten(sample_data(toolformer_data, sample_config["Toolformer"]))

    with open("benign.json", "w", encoding="utf-8") as f:
        json.dump(sampled_data, f, ensure_ascii=False, indent=4)
