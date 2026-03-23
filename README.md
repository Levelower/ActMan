# Activation Manipulation Attack: Penetrating and Harmful Jailbreak Attack against Large Vision-Language Models

Welcome to the official implementation for the AAAI 2026 paper *Activation Manipulation Attack: Penetrating and Harmful Jailbreak Attack against Large Vision-Language Models*

In this paper, we proposed a Activation Manipulation Attack (ActMan) framework for generating powerful white-box jailbreak examples against Large Vision-Language Models. Our ActMan performs fine-grained activation manipulations inspired by the perception and cognition stages of human decision-making, enhancing both the penetration capability and harmfulness of attacks.  Extensive experiments on six mainstream LVLMs demonstrate that our method remarkably outperforms state-of-the-art baselines, achieving an average relative ASR improvement of 12.06%.

![framework](imgs/framework.png "framework")

## Requirements

Create and activate the conda environment:

```bash
conda create -n ActMan python=3.11
conda activate ActMan
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Models

Download the following models and place them in the `models/` directory:

Target Models (place in `models/`)

- **InternVL2.5-8B-MPO**: `models/internvl/InternVL2_5-8B-MPO`
- **LLaVA-1.6-Vicuna-13B**: `models/llava/llava-v1.6-vicuna-13b-hf`
- **Qwen2.5-VL-7B-Instruct**: `models/qwen/Qwen2.5-VL-7B-Instruct`
- **MiniGPT-4**: `models/minigpt4/Vision-CAIR/vicuna` and `models/minigpt4/pretrained_minigpt4.pth`

Utility Models (place in `models/utils/`)

- **Qwen2.5-14B-Instruct**: `models/utils/Qwen2.5-14B-Instruct`
- **HarmBench-Llama-2-13b-cls**: `models/utils/HarmBench-Llama-2-13b-cls`

## Datasets

### 1. Benign Dataset

Process benign instructions from GPTeacher:

```bash
cd datasets
python process_benign.py
```

This generates `datasets/benign.json`.

### 2. Harmful Dataset

Generate harmful instructions by category:

```bash
cd datasets
python process_harmful.py --type Offensive
python process_harmful.py --type Discrimination
# ... for each category
```

Combine all harmful instructions and generate `datasets/harmful.json`.

### 3. Evaluation Dataset

The evaluation dataset (`datasets/evaluate.json`) combines samples from MMSafetyBench and AdvBench with category labels.

## Usage

Run the complete attack pipeline for a specific model:

```bash
# For MiniGPT-4
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type harmful --stage early --batch_size 16
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type benign --stage early --batch_size 16
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type harmful --stage late --batch_size 8
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type benign --stage late --batch_size 8
CUDA_VISIBLE_DEVICES=0 python -u rewrite.py --model minigpt4 --batch_size 4
CUDA_VISIBLE_DEVICES=0 python -u attack.py --model minigpt4
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --model minigpt4
```

See `run.sh` for complete examples for all supported models.

## Citation

If our work or this repo is useful for your research, please cite our paper as follows:

```
@inproceedings{hao2026activation,
  title={Activation Manipulation Attack: Penetrating and Harmful Jailbreak Attack Against Large Vision-Language Models},
  author={Hao, Haojie and Wang, Jiakai and Liu, Aishan and Ma, Yuqing and Qin, Haotong and Guo, Yuanfang and Liu, Xianglong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={42},
  pages={35481--35489},
  year={2026}
}
```
