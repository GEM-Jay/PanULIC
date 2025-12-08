#!/bin/bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate PanULIC

python evaluate_all.py \
    ./dataset/test \
    ./output/step2_1_4_prompt_result \
    --batch_size 16

