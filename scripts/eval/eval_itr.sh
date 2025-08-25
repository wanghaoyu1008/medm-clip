#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/ssd/wanghy/proj/GenMed-Pretrain/
CUDA_VISIONABLE_DEVICES="0" python pretrain/inference_itr.py \
    --pretrained_model ./output/CLIPrope-1001 \
    --data_root /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/ \
    --cap_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/preprocessed_32_256_256/ \
    --task ITR