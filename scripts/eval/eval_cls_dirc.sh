#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/ssd/wanghy/proj/GenMed-Pretrain/
CUDA_VISIONABLE_DEVICES="1" python pretrain/inference_cls.py \
    --pretrained_model ./output/CLIP2dsiglip-1011-freeze-clsfine \
    --data_root /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/ \
    --cap_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/preprocessed_32_256_256/ \
    --cls_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/multi_abnormality_labels/