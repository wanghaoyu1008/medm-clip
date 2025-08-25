import argparse
import json
import os
import os.path as osp
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
import transformers
from pretrain.utils.arguments import ModelArguments, DataArguments, TrainingArguments, set_seed

from pretrain.model.configuration_clip import CLIP_Config
from pretrain.model.modeling_clip import CLIP
from pretrain.model.modeling_cls import CLSModel

from safetensors.torch import load_file
from pretrain.dataset.m3ddataset import ITRDataset as M3DDataset
from pretrain.dataset.m3ddataset import DataCollator as M3DDataCollator
from pretrain.dataset.ctratedataset import ITRDataset, ITR4CLSDataset, DataCollator, CLSDataset, CLSDataCollator
from pretrain.utils.trainer import CustomTrainer, compute_metrics, cls_compute_metrics, preprocess_logits_for_metrics, cls_preprocess_logits_for_metrics
from transformers import Trainer

def train():
    print("*" * 30 + "Stage 1" + "*" * 30)
    print("Load args...")
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    set_seed(43)

    print("*" * 30 + "Stage 2" + "*" * 30)
    print("Load config and model...")
    config = CLIP_Config(model_args)
    # print("your CLIP Config is: ", config)
    if model_args._class:
        model = CLSModel(config)
    else:
        model = CLIP(config)

    # print(sum(p.numel() for p in model.parameters() if p.requires_grad))
    # return
    if model_args.pretrained_model is not None:
        # ckpt = torch.load(model_args.pretrained_model)
        ckpt = load_file(model_args.pretrained_model)
        model.load_state_dict(ckpt, strict=True)
        print("load pretrained model.")

    print("*" * 30 + "Stage 3" + "*" * 30)
    print("Create data_module...")

    if data_args.dataset == "m3d":
        train_dataset = M3DDataset(data_args, model.tokenizer, mode='train')
        eval_dataset = M3DDataset(data_args, model.tokenizer, mode='validation')
    elif data_args.dataset == "ctrate":
        if model_args._class:
            train_dataset = CLSDataset(data_args, mode='train')
            eval_dataset = CLSDataset(data_args, mode='validation')
        else:
            train_dataset = ITRDataset(data_args, model.tokenizer, mode='train')
            eval_dataset = ITRDataset(data_args, model.tokenizer, mode='validation')

    print("*" * 30 + "Stage 4" + "*" * 30)
    print("Create trainer and train...")

    if model_args.gather_loss and not model_args.local_loss:
        gather_all = True
    else:
        gather_all = False
    if data_args.dataset == "m3d":
        data_collator = M3DDataCollator(gather_all)
        c_m = compute_metrics
        p_l4m = preprocess_logits_for_metrics
    elif data_args.dataset == "ctrate":
        if model_args._class:
            data_collator = CLSDataCollator(gather_all)
            c_m = cls_compute_metrics
            p_l4m = cls_preprocess_logits_for_metrics
        else:
            data_collator = DataCollator(gather_all)
            c_m = compute_metrics
            p_l4m = preprocess_logits_for_metrics

    trainer = CustomTrainer(
                        model=model,
                        args=training_args,
                        data_collator=data_collator,
                        train_dataset=train_dataset,
                        eval_dataset=eval_dataset,
                        compute_metrics=c_m,
                        preprocess_logits_for_metrics=p_l4m,
                    )

    # if you want to resume your training, pls set the checkpoint in trainer.train(resume_from_checkpoint="")
    if training_args.resume_from_checkpoint is not None:
        trainer.train(resume_from_checkpoint = training_args.output_dir)
    else:
        trainer.train()

    print("*" * 30 + "Stage 5" + "*" * 30)
    print("Save model...")

    trainer.save_state()

    # if trainer.deepspeed:
    #     torch.cuda.synchronize()
    trainer.save_model(training_args.output_dir)

    # model.config.save_pretrained(training_args.output_dir)
    # model.save_pretrained(training_args.output_dir)

    state_dict = model.state_dict()
    torch.save(state_dict, os.path.join(training_args.output_dir, 'model_params.bin'))

if __name__ == "__main__":
    train()