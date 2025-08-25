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

class ITRDataset(Dataset):
    def __init__(self, args, tokenizer, mode="train"):
        def simpl(datas):
            '''
            提取数据文件夹编号
            '''
            datas_number = []
            for data in datas:
                image_path = data['image']
                sequence_number = image_path.split('/')[2]
                datas_number.append(sequence_number)
                # datas_number.append(data['image'])
            return datas_number

        self.args = args
        self.data_root = args.data_root
        self.tokenizer = tokenizer
        self.mode = mode

        with open(args.cap_data_path, 'r') as file:
            self.json_file = json.load(file)
        self.data_list = self.json_file[mode]
        # # 在这里筛选数据
        # if mode in ['train', 'validation']:
        #     self.data_list = [self.data_list[i] for i in range(0, len(self.data_list), 10)]

        # 屏蔽test同一文件夹下的train
        if mode in ['train', 'validation']:
            datas = self.data_list
            tests = simpl(self.json_file['test'])
            self.data_list = []
            for data in datas:
                image_path = data['image']
                sequence_number = image_path.split('/')[2]
                if not sequence_number in tests:
                    self.data_list.append(data)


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
                # some error
                image3d_path = image3d_path.replace("°", "deg") #
                image3d_abs_path = os.path.join(self.data_root, image3d_path)

                image3d = np.load(image3d_abs_path)  # nomalized 0-1, C,D,H,W
                # image3d = np.load(img_abs_path)[np.newaxis, ...]  # nomalized
                image3d = self.transform(image3d)

                text_path = data["text"]
                text_path = text_path.replace("°", "deg") #
                text_abs_path = os.path.join(self.data_root, text_path)
                with open(text_abs_path, 'r') as text_file:
                    raw_text = text_file.read()
                text = self.truncate_text(raw_text, self.args.max_length)

                text_tensor = self.tokenizer(
                    text, max_length=self.args.max_length, truncation=True, padding="max_length", return_tensors="pt"
                )

                input_id = text_tensor["input_ids"][0]
                if "attention_mask" in text_tensor:
                    attention_mask = text_tensor["attention_mask"][0]
                else:
                    attention_mask = None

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
class DataCollator:
    def __init__(self, gather_all):
        self.gather_all = gather_all
        self.slice_size = gather_all // 10

    def __call__(self, batch: list) -> dict:
        images3d, texts, input_ids, attention_mask = tuple(
            [b[key] for b in batch] for key in ('image3d', 'text', 'input_id', 'attention_mask'))

        images3d = torch.cat([_.unsqueeze(0) for _ in images3d], dim=0)
        input_ids = torch.cat([_.unsqueeze(0) for _ in input_ids], dim=0)
        if attention_mask[0] is not None:
            attention_mask = torch.cat([_.unsqueeze(0) for _ in attention_mask], dim=0)
        else:
            attention_mask = None
        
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
