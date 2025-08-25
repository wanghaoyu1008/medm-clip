import argparse
import json
import os
import os.path as osp
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModel, AutoConfig, AutoTokenizer

from pretrain.utils.arguments import set_seed
from pretrain.dataset.m3ddataset import ITRDataset as M3DDataset
from pretrain.dataset.m3ddataset import DataCollator as M3DDataCollator
from pretrain.model.configuration_clip import CLIP_Config
from pretrain.model.modeling_clip import CLIP

from pretrain.dataset.ctratedataset import ITRDataset, DataCollator
from pretrain.utils.eval import parse_args, calculate_recall

import torch.nn.functional as F

def main():
    print("*" * 30 + "Stage 1" + "*" * 30)
    print("Load args...")
    set_seed(42)
    args = parse_args()
    device = torch.device(args.device)

    print("*" * 30 + "Stage 2" + "*" * 30)
    print("Load config and model...")
    config = CLIP_Config.from_pretrained(args.pretrained_model)
    model = CLIP(config)
    
    dict_path = os.path.join(args.pretrained_model, 'model_params.bin')
    state_dict = torch.load(dict_path, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model = model.to(device)
    print("Loaded pretrained model.")

    print("*" * 30 + "Stage 3" + "*" * 30)
    print("Create data loader...")
    if args.dataset == "m3d":
        eval_dataset = M3DDataset(args, model.tokenizer, mode='test')
        dataloader = DataLoader(
                eval_dataset,
                batch_size=1,
                num_workers=32,
                pin_memory=True,
                shuffle=False,
                drop_last=False,
        )
    elif args.dataset == "ctrate":
        eval_dataset = ITRDataset(args, model.tokenizer, mode='validation')
        dataloader = DataLoader(
                eval_dataset,
                batch_size=1,
                num_workers=32,
                pin_memory=True,
                shuffle=False,
                drop_last=False,
        )
    
    if args.view:
        print("*" * 30 + "Stage 4" + "*" * 30)
        print("Visualizing attention...")
        image3d = eval_dataset[0]["image3d"].unsqueeze(0)
        all_attn = model.vision_encoder3d(image3d).attentions
        img_size = config.image3d_size
        patch_size = config.image3d_patch_size
        grid_size = [x // y for x, y in zip(img_size, patch_size)]
        def get_position_mapping(grid_size):
            positions = []
            for z in range(grid_size[0]):
                for y in range(grid_size[1]):
                    for x in range(grid_size[2]):
                        positions.append((z, y, x))
            return positions
        position_map = get_position_mapping(grid_size)

        import matplotlib.pyplot as plt

        def draw_attn(attn, position_map, title):
            all_attn = attn.mean(dim=1).squeeze().detach().numpy()[:128, :128]
            fig, ax = plt.subplots(figsize=(8, 8), dpi=100)
            im = ax.imshow(all_attn, cmap='plasma', aspect='auto')
            ax.set_xticks([])
            ax.set_yticks([])
            cbar = fig.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('Attention Weight', rotation=270, labelpad=15)
            plt.title("Attention Matrix", pad=20)
            plt.tight_layout()
            plt.savefig(f'{title}attn_matrix.png')

        draw_attn(all_attn[-1], position_map, "_-1_")
        draw_attn(all_attn[5], position_map, "_5_")
        mean_attn = torch.stack(all_attn).mean(dim=0)
        draw_attn(mean_attn, position_map, "_mean_")
        exit()

    print("*" * 30 + "Stage 4" + "*" * 30)
    print("Running inference for ITR task...")
    txt_feats_all = []
    img_feats_all = []
    for sample in tqdm(dataloader):
        input_ids = sample["input_id"].to(device=device)
        if "attention_mask" in sample:
            attention_mask = sample["attention_mask"].to(device=device)
        else:
            attention_mask = None
        images3d = sample["image3d"].to(device=device)
        with torch.inference_mode():
            image3d_features, _ = model.vision_encoder3d(images3d)
            image3d_features = model.mm_vision3d_proj(image3d_features)
            image3d_features = F.normalize(image3d_features, dim=-1)
            image3d_features = image3d_features[:, 0]

            text_features = model.text_encoder(input_ids, attention_mask)["last_hidden_state"]
            text_features = model.mm_language_proj(text_features)
            text_features = F.normalize(text_features, dim=-1)
            text_features = text_features[:, 0]
        txt_feats_all.append(text_features.detach().cpu())
        img_feats_all.append(image3d_features.detach().cpu())

    txt_feats_all = torch.cat(txt_feats_all, dim=0)
    img_feats_all = torch.cat(img_feats_all, dim=0)

    scores_mat = torch.matmul(img_feats_all, txt_feats_all.transpose(0, 1))

    ir_r1 = calculate_recall(scores_mat, 1)
    ir_r5 = calculate_recall(scores_mat, 5)
    ir_r10 = calculate_recall(scores_mat, 10)
    ir_r50 = calculate_recall(scores_mat, 50)
    ir_r100 = calculate_recall(scores_mat, 100)
    tr_r1 = calculate_recall(scores_mat.transpose(0, 1), 1)
    tr_r5 = calculate_recall(scores_mat.transpose(0, 1), 5)
    tr_r10 = calculate_recall(scores_mat.transpose(0, 1), 10)
    tr_r50 = calculate_recall(scores_mat.transpose(0, 1), 50)
    tr_r100 = calculate_recall(scores_mat.transpose(0, 1), 100)
    
    print("\nImage-to-Text Retrieval Metrics:")
    print(f"IR_R1: {ir_r1:.4f} | IR_R5: {ir_r5:.4f} | IR_R10: {ir_r10:.4f}")
    print(f"IR_R50: {ir_r50:.4f} | IR_R100: {ir_r100:.4f}")
    
    print("\nText-to-Image Retrieval Metrics:")
    print(f"TR_R1: {tr_r1:.4f} | TR_R5: {tr_r5:.4f} | TR_R10: {tr_r10:.4f}")
    print(f"TR_R50: {tr_r50:.4f} | TR_R100: {tr_r100:.4f}")

if __name__ == "__main__":
    main()