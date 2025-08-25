import argparse
import json
import os
import os.path as osp
from tqdm import tqdm
import numpy as np
import csv

import torch
from torch.utils.data import DataLoader
import transformers
from transformers import AutoModel, AutoConfig, AutoTokenizer

from pretrain.utils.arguments import set_seed
from pretrain.dataset.m3ddataset import ITRDataset as M3DDataset
from pretrain.dataset.m3ddataset import DataCollator as M3DDataCollator
from pretrain.model.configuration_clip import CLIP_Config
from pretrain.model.modeling_clip import CLIP

from pretrain.dataset.ctratedataset import CLSDataset
from pretrain.utils.eval import parse_args, calculate_average, find_threshold

import torch.nn.functional as F

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score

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
    eval_dataset = CLSDataset(args, mode='validation')
    dataloader = DataLoader(
            eval_dataset,
            batch_size=1,
            num_workers=32,
            pin_memory=True,
            shuffle=False,
            drop_last=False,
    )
    cls_data_path = os.path.join(args.cls_data_path, "valid_predicted_labels.csv")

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
    print("Running inference for CLS task...")
    txt_feats_all = []
    with open(cls_data_path, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            label_names = row[1:]
            break
    template = "{abnormality} is {negation}present."
    texts = []
    for label in label_names:
        texts.append(template.format(abnormality=label, negation=""))
        texts.append(template.format(abnormality=label, negation="not "))
    
    for sample in texts:
        text_tensor = model.tokenizer(
                sample, max_length=args.max_length, truncation=True, padding="max_length", return_tensors="pt"
            )
        input_ids = text_tensor["input_ids"].to(device=device)
        attention_mask = text_tensor["attention_mask"].to(device=device)
        with torch.inference_mode():
            text_features = model.text_encoder(input_ids, attention_mask).last_hidden_state
            text_features = model.mm_language_proj(text_features)
            text_features = F.normalize(text_features, dim=-1)
            text_features = text_features[:, 0]
        txt_feats_all.append(text_features.detach().cpu())
    txt_feats_all = torch.cat(txt_feats_all, dim=0)
    
    img3d_feats_all = []
    label_feats_all = []
    for sample in tqdm(dataloader):
        images3d = sample["image3d"].to(device=device)
        labels = sample["labels"].to(device=device)
        with torch.inference_mode():
            image3d_features = model.vision_encoder3d(images3d).last_hidden_state
            pooled_image3d, attn_weights = model.attn_pool(
                image3d_features.permute(1, 0, 2),  # (seq_len, batch, dim)
                return_attn=True
            )
            image3d_features = model.mm_vision3d_proj(pooled_image3d)
            image3d_features = F.normalize(image3d_features, dim=-1)
        img3d_feats_all.append(image3d_features.detach().cpu())
        label_feats_all.append(labels.cpu())
    img3d_feats_all = torch.cat(img3d_feats_all, dim=0)
    label_feats_all = torch.cat(label_feats_all, dim=0)

    scores_mat = torch.matmul(img3d_feats_all, txt_feats_all.transpose(0, 1))

    f1_all = []
    acc_all = []
    precision_all = []
    recall_all = []
    ROC_all = []
    pred_all = []
    for jj in range(18):
        probs = []
        for ii in range(len(img3d_feats_all)):
            probs.append(scores_mat[ii][jj*2]/(scores_mat[ii][jj*2]+scores_mat[ii][jj*2+1]))
        probs = np.array(probs)
        true_labels = label_feats_all[:, jj].cpu().numpy()
        threshold, _ = find_threshold(probs, true_labels)
        pred = (probs > threshold).astype(int)
        f1 = f1_score(true_labels, pred, average="binary")
        acc = accuracy_score(true_labels, pred)
        precision = precision_score(true_labels, pred)
        recall = recall_score(true_labels, pred)
        AUC = roc_auc_score(true_labels, probs)
        ROC_all.append(AUC)
        f1_all.append(f1)
        acc_all.append(acc)
        precision_all.append(precision)
        recall_all.append(recall)
        pred_all.append(pred)

    AUROC = calculate_average(ROC_all)
    precision_avg = calculate_average(precision_all)
    acc_avg = calculate_average(acc_all)
    f1_avg = calculate_average(f1_all)
    recall_avg = calculate_average(recall_all)
    
    print("\nClassification Metrics:")
    print(f"AUROC: {AUROC:.4f} | F1: {f1_avg:.4f}")
    print(f"Precision: {precision_avg:.4f} | Recall: {recall_avg:.4f}")
    print(f"Accuracy: {acc_avg:.4f}")

if __name__ == "__main__":
    main()