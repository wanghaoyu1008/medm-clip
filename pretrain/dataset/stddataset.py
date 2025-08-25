"""
JSON File Structure Specification for cap_data_path

This JSON file stores multimodal medical imaging datasets supporting two tasks:
1. Image-Text Retrieval (ITRDataset)
2. Image Classification (CLSDataset)

Required structure:
{
    "train": [   // Training set
        {       // Each sample is a dictionary
            "image3d": "relative/path/to/3D_scan.npy",  // Path relative to data_root
            "text": "Detailed textual description of the scan",  // For retrieval tasks
            "labels": [0, 1, 0, 1]  // List of labels for classification (multi-label)
        },
        // ... more training samples ...
    ],
    "validation": [  // Validation set
        {
            "image3d": ...,
            "text": ...,
            "labels": ...
        },
        // ... more validation samples ...
    ],
    "test": [  // Test set (optional)
        {
            "image3d": ...,
            "text": ...,
            "labels": ...
        },
        // ... more test samples ...
    ]
}

Key fields:
1. image3d (string):
   - Relative path to .npy file containing 3D scan data
   - Full path is constructed as os.path.join(data_root, image3d)
   - Example: "CT_scans/patient_001.npy"

2. text (string):
   - Textual description of the medical scan (for retrieval tasks)
   - Automatically truncated to max_length in ITRDataset
   - Example: "A 3cm nodule in the upper left lobe with smooth margins"

3. labels (list):
   - Multi-label classification targets
   - Must be a list of numbers (integers or floats)
   - Should have consistent length across all samples
   - Example (binary): [0, 1] for negative/positive
   - Example (multi-label): [1, 0, 0, 1] indicating presence of two conditions

Dataset mode handling:
- ITRDataset and CLSDataset select subsets using the mode parameter ("train", "validation", or "test")
- Validation set is limited to first 512 samples (only in "validation" mode)

Special processing:
1. Path resolution:
   - Full path = os.path.join(data_root, image3d)
   
2. Data loading:
   - 3D scans loaded via np.load() as numpy arrays
   - Text converted to token IDs using tokenizer
   - Labels directly converted to torch.Tensor
"""

import os
import json
import torch
import random
import numpy as np
import monai.transforms as mtf
from monai.data import set_track_meta
from torch.utils.data import Dataset
from dataclasses import dataclass
import csv

class ITRDataset(Dataset):
    def __init__(self, args, tokenizer, mode="train"):
        self.args = args
        self.data_root = args.data_root
        self.tokenizer = tokenizer
        self.mode = mode
        with open(args.cap_data_path, 'r') as file:
            self.json_file = json.load(file)
        self.data_list = self.json_file[mode]

        train_transform = mtf.Compose(
            [
                mtf.RandRotate90(prob=0.5, spatial_axes=(1, 2)),
                mtf.RandFlip(prob=0.10, spatial_axis=0),
                mtf.RandFlip(prob=0.10, spatial_axis=1),
                mtf.RandFlip(prob=0.10, spatial_axis=2),
                mtf.RandScaleIntensity(factors=0.1, prob=0.5),
                mtf.RandShiftIntensity(offsets=0.1, prob=0.5),

                mtf.ToTensor(dtype=torch.float),
            ]
        )

        val_transform = mtf.Compose(
                [
                    mtf.ToTensor(dtype=torch.float),
                ]
            )
        set_track_meta(False)

        if mode == 'train':
            self.transform = train_transform
        elif mode == 'validation':
            self.transform = val_transform
            self.data_list = self.data_list[:512]
        elif 'test' in mode:
            self.transform = val_transform

    def __len__(self):
        return len(self.data_list)

    def truncate_text(self, input_text, max_tokens):
        def count_tokens(text):
            tokens = self.tokenizer.encode(text, add_special_tokens=True)
            return len(tokens)

        if count_tokens(input_text) <= max_tokens:
            return input_text

        sentences = input_text.split('.')

        selected_sentences = []
        current_tokens = 0

        if sentences:
            selected_sentences.append(sentences.pop(0))

        while current_tokens <= max_tokens and sentences:
            random_sentence = random.choice(sentences)
            new_tokens_len = count_tokens(random_sentence)
            if current_tokens + new_tokens_len <= max_tokens and random_sentence not in selected_sentences:
                selected_sentences.append(random_sentence)
                current_tokens += new_tokens_len
            else:
                sentences.remove(random_sentence)

        truncated_text = '.'.join(selected_sentences)
        return truncated_text

    def __getitem__(self, idx):
        max_attempts = 100
        for _ in range(max_attempts):
            try:
                data = self.data_list[idx]
                image3d_path = os.path.join(self.data_root, data['image3d'])

                image3d = np.load(image3d_path)
                image3d = self.transform(image3d)

                text = data['text']
                text = self.truncate_text(text, self.args.max_length)

                text_tensor = self.tokenizer(
                    text, max_length=self.args.max_length, truncation=True, padding="max_length", return_tensors="pt"
                )
                input_id = text_tensor['input_ids'][0]

                ret = {
                    'image3d': image3d,
                    'text': text,
                    'input_id': input_id,
                    'question_type': "Image_text_retrieval",
                }
                if "attention_mask" in text_tensor:
                    attention_mask = text_tensor["attention_mask"][0]
                    ret['attention_mask'] = attention_mask
                return ret

            except Exception as e:
                print(f"Error in __getitem__ at index {idx}: {e}")
                idx = random.randint(0, len(self.data_list) - 1)


@dataclass
class ITRDataCollator:
    def __init__(self, gather_all):
        self.gather_all = gather_all
        self.slice_size = gather_all // 10

    def __call__(self, batch: list) -> dict:
        images3d, texts, input_ids, attention_mask = tuple(
            [b[key] for b in batch] for key in ('image3d', 'text', 'input_id', 'attention_mask'))
        images3d = torch.cat([_.unsqueeze(0) for _ in images3d], dim=0)
        input_ids = torch.cat([_.unsqueeze(0) for _ in input_ids], dim=0)
        attention_mask = torch.cat([_.unsqueeze(0) for _ in attention_mask], dim=0)
        
        batch_size = images3d.shape[0]
        if self.gather_all:
            world_size = torch.distributed.get_world_size()
            batch_size *= world_size

        labels = torch.arange(batch_size, device=images3d.device, dtype=torch.long)

        return_dict = dict(
            images3d=images3d,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

        return return_dict
    


class CLSDataset(Dataset):
    def __init__(self, args, mode="train"):
        self.args = args
        self.data_root = args.data_root
        self.mode = mode
        with open(args.cap_data_path, 'r') as file:
            self.json_file = json.load(file)
        self.data_list = self.json_file[mode]


        train_transform = mtf.Compose(
            [
                mtf.RandRotate90(prob=0.5, spatial_axes=(1, 2)),
                mtf.RandFlip(prob=0.10, spatial_axis=0),
                mtf.RandFlip(prob=0.10, spatial_axis=1),
                mtf.RandFlip(prob=0.10, spatial_axis=2),
                mtf.RandScaleIntensity(factors=0.1, prob=0.5),
                mtf.RandShiftIntensity(offsets=0.1, prob=0.5),

                mtf.ToTensor(dtype=torch.float),
            ]
        )

        val_transform = mtf.Compose(
                [
                    mtf.ToTensor(dtype=torch.float),
                ]
            )
        set_track_meta(False)

        if mode == 'train':
            self.transform = train_transform
        elif mode == 'validation':
            self.transform = val_transform
            self.data_list = self.data_list[:512]
        elif 'test' in mode:
            self.transform = val_transform

    def __len__(self):
        return len(self.data_list)

    def truncate_text(self, input_text, max_tokens):
        def count_tokens(text):
            tokens = self.tokenizer.encode(text, add_special_tokens=True)
            return len(tokens)

        if count_tokens(input_text) <= max_tokens:
            return input_text

        sentences = input_text.split('.')

        selected_sentences = []
        current_tokens = 0

        if sentences:
            selected_sentences.append(sentences.pop(0))

        while current_tokens <= max_tokens and sentences:
            random_sentence = random.choice(sentences)
            new_tokens_len = count_tokens(random_sentence)
            if current_tokens + new_tokens_len <= max_tokens and random_sentence not in selected_sentences:
                selected_sentences.append(random_sentence)
                current_tokens += new_tokens_len
            else:
                sentences.remove(random_sentence)

        truncated_text = '.'.join(selected_sentences)
        return truncated_text

    def __getitem__(self, idx):
        max_attempts = 100
        for _ in range(max_attempts):
            try:
                data = self.data_list[idx]
                image3d_path = os.path.join(self.data_root, data['image3d'])

                image3d = np.load(image3d_path)
                image3d = self.transform(image3d)

                labels = torch.from_numpy(np.array(data["labels"]))

                ret = {
                    'image3d': image3d,
                    'labels': labels,
                    'question_type': "Predict_labels",
                }
                return ret

            except Exception as e:
                print(f"Error in __getitem__ at index {idx}: {e}")
                idx = random.randint(0, len(self.data_list) - 1)

@dataclass
class CLSDataCollator:
    def __init__(self, gather_all):
        self.gather_all = gather_all
        self.slice_size = gather_all // 10

    def __call__(self, batch: list) -> dict:
        images3d, labels = tuple(
            [b[key] for b in batch] for key in ('image3d', 'labels'))

        images3d = torch.cat([_.unsqueeze(0) for _ in images3d], dim=0)
        labels = torch.cat([_.unsqueeze(0) for _ in labels], dim=0)

        batch_size = images3d.shape[0]
        if self.gather_all:
            world_size = torch.distributed.get_world_size()
            batch_size *= world_size

        return_dict = dict(
            images3d=images3d,
            labels=labels,
        )

        return return_dict