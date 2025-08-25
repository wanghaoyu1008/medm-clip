#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/ssd/wanghy/proj/GenMed-Pretrain/
nohup deepspeed --include localhost:4,5,6,7 --master_port 29503 pretrain/train.py \
    --deepspeed zero2.json \
    --language_model_name_or_path /ssd/wanghy/pretrained/bert_base_uncased/ \
    --local_loss False \
    --gather_loss True \
    --bf16 True \
    --output_dir ./output/CLIProperot-0004 \
    --num_train_epochs 27 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "steps" \
    --eval_accumulation_steps 1 \
    --eval_steps 0.04 \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate 4e-6 \
    --weight_decay 0.08 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 0.001 \
    --gradient_checkpointing False \
    --dataloader_pin_memory True \
    --dataloader_num_workers 20 \
    --report_to tensorboard \
    --data_root /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/ \
    --cap_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/preprocessed_32_256_256/ \
    --cls_data_path /hdd/common/datasets/medical-image-analysis/CT-RATE/dataset/multi_abnormality_labels/ \
    --image3d_model "vit" \
    --text_model "bert" \
    --image3d_pos_embed "rope" \
    > nohup_cliprope_.out 2>&1 &