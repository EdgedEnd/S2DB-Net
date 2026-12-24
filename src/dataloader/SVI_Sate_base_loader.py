import os
import torch
import numpy as np
from torch.utils import data
import torchvision.transforms as transforms
from skimage.io import imread

# Normalization transform
normalize = transforms.Compose([
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

class DatasetLoader(data.Dataset):
    def __init__(self, cfg, split='train'):
        self.split = split
        self.root = os.path.join(cfg['root'], split)

        # Dataset folder paths
        self.gt_folder = cfg['gt_folder']
        self.sate_folder = cfg['sate_folder']
        self.svi_folder = cfg['svi_folder']

        # Load filenames
        self.files_sate = sorted(os.listdir(os.path.join(self.root, self.sate_folder)))
        self.files_svi = sorted(os.listdir(os.path.join(self.root, self.svi_folder)))
        self.files_gt = sorted(os.listdir(os.path.join(self.root, self.gt_folder)))

        # Ensure data alignment
        _files_sate_jpg = [f.replace('.png', '.jpg') for f in self.files_sate]
        assert _files_sate_jpg == self.files_svi, "Satellite and street-view image filenames do not match"
        if not self.files_sate or self.files_sate != self.files_gt:
            raise ValueError(f"请检查卫星影像与标签文件名是否一致，数据目录为 {self.root}")
        
        self.envs = np.array([os.path.splitext(f)[0] for f in self.files_sate])
        self.available_idx = np.arange(len(self.files_sate))

    def __len__(self):
        return len(self.available_idx)

    def __getitem__(self, index):
        env_index = self.available_idx[index]
        file_sate = self.files_sate[env_index]
        file_svi = self.files_svi[env_index]
        
        # Read image data
        img_sate = imread(os.path.join(self.root, self.sate_folder, file_sate))
        img_svi = imread(os.path.join(self.root, self.svi_folder, file_svi))
        semmap_gt = imread(os.path.join(self.root, self.gt_folder, file_sate))
        # 将前景像素值 255 转换为类别编号 1。
        semmap_gt[semmap_gt == 255] = 1

        # Normalize images
        img_sate_norm = self.normalize_image(img_sate)
        img_svi_norm = self.normalize_image(img_svi)
        
        return img_sate_norm, img_svi_norm, semmap_gt, file_sate
    
    @staticmethod
    def normalize_image(image):
        """Normalize image data and convert to tensor"""
        image = image.astype(np.float32) / 255.0
        image = torch.FloatTensor(image).permute(2, 0, 1)
        image = normalize(image)
        return image
