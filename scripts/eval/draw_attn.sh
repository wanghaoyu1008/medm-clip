#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/ssd/wanghy/proj/GenMed-Pretrain/
python pretrain/inference.py \
    --device cpu \
    --view \
    --pretrained_model ./output/CLIP-0002 \
    --data_root /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/ \
    --cap_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/preprocessed_32_256_256/ \
    --cls_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/multi_abnormality_labels/