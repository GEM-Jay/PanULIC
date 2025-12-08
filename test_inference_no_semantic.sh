#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate PanULIC

python -W ignore inference_no_semantic.py \
    --ckpt ./weight/step2_1_4_prompt/last.ckpt \
    --input ./dataset/test/ \
    --output output/step2_1_4_no_semantic_result \
    --steps 5
