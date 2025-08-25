#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/ssd/wanghy/proj/GenMed-Pretrain/
CUDA_VISIONABLE_DEVICES="1" python pretrain/inference_itr.py \
    --pretrained_model ./output/m3dCLIP-1002 \
    --data_root /hdd/common/datasets/medical-image-analysis/M3D/M3D_hf/ \
    --cap_data_path /hdd/common/datasets/medical-image-analysis/M3D/M3D_hf/M3D_Cap_npy/M3D_Cap.json \
    --task ITR \
    --dataset m3d