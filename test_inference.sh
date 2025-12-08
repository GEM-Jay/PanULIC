#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate PanULIC

python -W ignore inference.py \
    --ckpt ./weight/step2_1_4_prompt/last.ckpt \
    --input ./dataset/test/ \
    --output output/step2_1_4_prompt_result \
    --prompt_json ./prompt/test_prompt.json \
    --steps 5
