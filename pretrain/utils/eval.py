import torch
import argparse
import numpy as np

def find_threshold(prob, true_labels):
    best_threshold = 0
    best_roc = 10000
    for threshold in np.linspace(0, 1, 100):
        pred = (prob > threshold).astype(int)
        TP = ((pred == 1) & (true_labels == 1)).sum()
        FP = ((pred == 1) & (true_labels == 0)).sum()
        TN = ((pred == 0) & (true_labels == 0)).sum()
        FN = ((pred == 0) & (true_labels == 1)).sum()
        TPR = TP / (TP + FN) if (TP + FN) > 0 else 0
        FPR = FP / (FP + TN) if (FP + TN) > 0 else 0
        roc_dist = (1 - TPR)**2 + FPR**2
        if roc_dist < best_roc:
            best_roc = roc_dist
            best_threshold = threshold
    return best_threshold, best_roc

def calculate_average(numbers, weights = None):
    if weights is None:
        weights = [1] * len(numbers)
    weighted_sum = sum(n * w for n, w in zip(numbers, weights))
    total_weight = sum(weights)
    average = weighted_sum / total_weight
    return average

def calculate_recall(similarity_matrix, k):
    _, topk_indices = similarity_matrix.topk(k, dim=1)
    diagonal_indices = torch.arange(similarity_matrix.size(0)).to(similarity_matrix.device)
    correct_matches = torch.eq(topk_indices, diagonal_indices.view(-1, 1))
    recall_at_k = correct_matches.float().sum(dim=1).mean()
    return recall_at_k

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--view", action="store_true", help="only draw attn")
    parser.add_argument('--task', type=str, default="CLS")
    parser.add_argument('--pretrained_model', type=str, default=None)
    parser.add_argument('--max_length', type=int, default=512)
    parser.add_argument('--device', type=str, default="cuda", choices=["cuda", "cpu"])

    # data
    parser.add_argument('--dataset', type=str, default="ctrate")
    parser.add_argument('--data_root', type=str, default="./Data/data/")
    parser.add_argument('--cap_data_path', type=str, default="./Data/data/M3D_Cap_npy/M3D_Cap_eh.json")
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--cls_data_path', type=str, default="./Data/data/M3D_Cap_npy/M3D_Cap_eh.json")
    return parser.parse_args(args)
