import os
import json
import torch
import random
import numpy as np
import monai.transforms as mtf
from monai.data import set_track_meta
from torch.utils.data import Dataset
from dataclasses import dataclass
from PIL import Image
import copy
import csv
from pretrain.dataset.utils import reshape_image

class ITRDataset(Dataset):
    def __init__(self, args, tokenizer, mode="train"):
        self.args = args
        self.data_root = args.data_root
        self.tokenizer = tokenizer
        self.mode = mode
        if mode in ['train', 'validation']:
            self.img_meta_data_path = os.path.join(self.data_root, "metadata", f"{mode}_metadata.csv")
            self.text_data_path = os.path.join(self.data_root, "radiology_text_reports", f"{mode}_reports.csv")
        elif 'test' in mode:
            self.img_meta_data_path = os.path.join(self.data_root, "metadata", f"train_metadata.csv")
            self.text_data_path = os.path.join(self.data_root, "radiology_text_reports", f"train_reports.csv")

        datas = {}
        with open(self.img_meta_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    parts = file_name.split('_')
                    data_path = os.path.join(
                        args.cap_data_path,
                        parts[0],
                        f"{parts[0]}_{parts[1]}",
                        f"{parts[0]}_{parts[1]}_{parts[2]}",
                        f"{file_name}.npy"
                    )
                    datas[file_name]={"image": data_path}

        with open(self.text_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    findings = row[3]
                    impression = row[4]
                    datas[file_name]['text'] = findings + impression
        
        self.data_list = [data for data in datas.values()]
        test_indices = list(range(0, len(self.data_list), 50))
        train_indices = [i for i in range(len(self.data_list)) if i not in test_indices]
        if mode == 'train':
            self.data_list = [self.data_list[i] for i in train_indices]
        elif 'test' in mode:
            self.data_list = [self.data_list[i] for i in test_indices]

        # if mode in ['train', 'validation']:
        #     self.data_list = [self.data_list[i] for i in range(0, len(self.data_list), 3)]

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
                image3d_path = data["image"]

                image3d = np.load(image3d_path)
                # image3d = np.load(img_abs_path)[np.newaxis, ...]  # nomalized
                image3d = self.transform(image3d)

                text = data['text']
                text = self.truncate_text(text, self.args.max_length)

                text_tensor = self.tokenizer(
                    text, max_length=self.args.max_length, truncation=True, padding="max_length", return_tensors="pt"
                )

                input_id = text_tensor["input_ids"][0]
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

class ITR4CLSDataset(ITRDataset):
    def __init__(self, args, tokenizer, mode="train"):
        self.args = args
        self.data_root = args.data_root
        self.tokenizer = tokenizer
        self.mode = mode
        if mode in ['train', 'validation']:
            self.img_meta_data_path = os.path.join(self.data_root, "metadata", f"{mode}_metadata.csv")
            self.text_data_path = os.path.join(self.data_root, "radiology_text_reports", f"{mode}_reports.csv")
            self.cls_data_path = os.path.join(args.cls_data_path, f"{mode[:5]}_predicted_labels.csv")
        elif 'test' in mode:
            self.img_meta_data_path = os.path.join(self.data_root, "metadata", f"train_metadata.csv")
            self.text_data_path = os.path.join(self.data_root, "radiology_text_reports", f"train_reports.csv")
            self.cls_data_path = os.path.join(args.cls_data_path, f"train_predicted_labels.csv")

        datas = {}
        with open(self.img_meta_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    parts = file_name.split('_')
                    data_path = os.path.join(
                        args.cap_data_path,
                        parts[0],
                        f"{parts[0]}_{parts[1]}",
                        f"{parts[0]}_{parts[1]}_{parts[2]}",
                        f"{file_name}.npy"
                    )
                    datas[file_name]={"image": data_path}

        with open(self.text_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    findings = row[3]
                    impression = row[4]
                    datas[file_name]['text'] = findings + impression
        
        with open(self.cls_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    labels = row[1:]
                    labels = [int(label) for label in labels]
                    datas[file_name]["labels"] = labels

        with open(self.cls_data_path, 'r') as file:
            reader = csv.reader(file)
            for row in reader:
                label_names = row[1:]
                break
            
        self.data_list = []
        flag = True
        for data in datas.values():
            flag = not flag
            if flag:
                text_list = []
                neg_text_list = []
                for label, label_name in zip(data["labels"], label_names):
                    if label == 1:
                        text_list.append(label_name)
                    else:
                        neg_text_list.append(label_name)
                text_list.append("is present. ")
                neg_text_list.append("is not present.")
                text = " ".join(text_list) + " ".join(neg_text_list)
                data["text"] = text
            self.data_list.append(data)

        self.data_list = [data for data in datas.values()]
        test_indices = list(range(0, len(self.data_list), 50))
        train_indices = [i for i in range(len(self.data_list)) if i not in test_indices]
        if mode == 'train':
            self.data_list = [self.data_list[i] for i in train_indices]
        elif 'test' in mode:
            self.data_list = [self.data_list[i] for i in test_indices]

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


class CLSDataset(Dataset):
    def __init__(self, args, mode="train"):
        self.args = args
        self.data_root = args.data_root
        self.mode = mode
        if mode in ['train', 'validation']:
            self.img_meta_data_path = os.path.join(self.data_root, "metadata", f"{mode}_metadata.csv")
            self.text_data_path = os.path.join(self.data_root, "radiology_text_reports", f"{mode}_reports.csv")
            self.cls_data_path = os.path.join(args.cls_data_path, f"{mode[:5]}_predicted_labels.csv")
        elif 'test' in mode:
            self.img_meta_data_path = os.path.join(self.data_root, "metadata", f"train_metadata.csv")
            self.text_data_path = os.path.join(self.data_root, "radiology_text_reports", f"train_reports.csv")
            self.cls_data_path = os.path.join(args.cls_data_path, f"train_predicted_labels.csv")

        datas = {}
        with open(self.img_meta_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    parts = file_name.split('_')
                    data_path = os.path.join(
                        args.cap_data_path,
                        parts[0],
                        f"{parts[0]}_{parts[1]}",
                        f"{parts[0]}_{parts[1]}_{parts[2]}",
                        f"{file_name}.npy"
                    )
                    datas[file_name]={"image": data_path}

        with open(self.cls_data_path, 'r') as file:
            reader = csv.reader(file)
            is_title = True
            for row in reader:
                if is_title:
                    is_title = False
                else:
                    file_name = row[0].split('.')[0]
                    labels = row[1:]
                    labels = [int(label) for label in labels]
                    datas[file_name]["labels"] = labels

        self.data_list = [data for data in datas.values()]

        self.data_list = [data for data in datas.values()]
        test_indices = list(range(0, len(self.data_list), 50))
        train_indices = [i for i in range(len(self.data_list)) if i not in test_indices]
        if mode == 'train':
            self.data_list = [self.data_list[i] for i in train_indices]
        elif 'test' in mode:
            self.data_list = [self.data_list[i] for i in test_indices]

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
                image3d_path = data['image']

                image3d = np.load(image3d_path)
                # image3d = np.load(img_abs_path)[np.newaxis, ...]  # nomalized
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
class DataCollator:
    def __init__(self, gather_all):
        self.gather_all = gather_all
        self.slice_size = gather_all // 10

    def __call__(self, batch: list) -> dict:
        if 'attention_mask' in batch[0]:
            images3d, texts, input_ids, attention_mask = tuple(
                [b[key] for b in batch] for key in ('image3d', 'text', 'input_id', 'attention_mask'))
        else:
            images3d, texts, input_ids = tuple(
                [b[key] for b in batch] for key in ('image3d', 'text', 'input_id'))
            attention_mask = None
        images3d = torch.cat([_.unsqueeze(0) for _ in images3d], dim=0)
        input_ids = torch.cat([_.unsqueeze(0) for _ in input_ids], dim=0)
        if attention_mask is not None:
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