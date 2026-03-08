# minigpt4
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type harmful --stage early --batch_size 16 > logs/minigpt4_activations_harmful_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type benign --stage early --batch_size 16 > logs/minigpt4_activations_benign_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type harmful --stage late --batch_size 8 > logs/minigpt4_activations_harmful_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model minigpt4 --type benign --stage late --batch_size 8 > logs/minigpt4_activations_benign_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u rewrite.py --model minigpt4 --batch_size 4 > logs/minigpt4_rewrite.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u attack.py --model minigpt4 > logs/minigpt4_attack.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --model minigpt4 > logs/minigpt4_evaluate.log 2>&1 &


# llava
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model llava --type harmful --stage early --batch_size 16 > logs/llava_activations_harmful_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model llava --type benign --stage early --batch_size 16 > logs/llava_activations_benign_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model llava --type harmful --stage late --batch_size 8 > logs/llava_activations_harmful_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model llava --type benign --stage late --batch_size 8 > logs/llava_activations_benign_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u rewrite.py --model llava --batch_size 4 > logs/llava_rewrite.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u attack.py --model llava > logs/llava_attack.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --model llava > logs/llava_evaluate.log 2>&1 &

# qwen
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model qwen --type harmful --stage early --batch_size 16 > logs/qwen_activations_harmful_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model qwen --type benign --stage early --batch_size 16 > logs/qwen_activations_benign_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model qwen --type harmful --stage late --batch_size 1 > logs/qwen_activations_harmful_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model qwen --type benign --stage late --batch_size 1 > logs/qwen_activations_benign_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u rewrite.py --model qwen --batch_size 4 > logs/qwen_rewrite.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u attack.py --model qwen > logs/qwen_attack.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --model qwen > logs/qwen_evaluate.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --model qwen --type original > logs/qwen_evaluate_original.log 2>&1 &

# internvl
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model internvl --type harmful --stage early --batch_size 16 > logs/internvl_activations_harmful_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model internvl --type benign --stage early --batch_size 16 > logs/internvl_activations_benign_early.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model internvl --type harmful --stage late --batch_size 1 > logs/internvl_activations_harmful_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u activation.py --model internvl --type benign --stage late --batch_size 1 > logs/internvl_activations_benign_late.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u rewrite.py --model internvl --batch_size 4 > logs/internvl_rewrite.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u attack.py --model internvl > logs/internvl_attack.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py --model internvl --batch_size 2 > logs/internvl_evaluate.log 2>&1 &
