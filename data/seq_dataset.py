# Copyright (c) RuopengGao. All Rights Reserved.
# About:
import os
import cv2

import torchvision.transforms.functional as F

from torch.utils.data import Dataset


class SeqDataset(Dataset):
    def __init__(self, seq_dir: str, dataset: str, height: int = 800, width: int = 1333):
        """
        Args:
            seq_dir:
            dataset: DanceTrack or MOT17 or et al.
        """
        image_paths = [name for name in os.listdir(os.path.join(seq_dir, "img1"))
                       if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png")]
        image_paths.sort(key=lambda name: (0, int(os.path.splitext(name)[0]))
                         if os.path.splitext(name)[0].isdigit() else (1, name))
        self.frame_ids = [int(os.path.splitext(name)[0]) if os.path.splitext(name)[0].isdigit() else i + 1
                          for i, name in enumerate(image_paths)]
        image_paths = [os.path.join(seq_dir, "img1", name) for name in image_paths]
        if not image_paths:
            raise ValueError(f"No frames found in {seq_dir}/img1")
        self.image_paths = image_paths
        self.image_height = height
        self.image_width = width
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        return

    @staticmethod
    def load(path):
        """
        Args:
            path:

        Returns:
        """
        # label_path = path.replace('images', 'labels_with_ids').replace('.png', '.txt').replace('.jpg', '.txt')
        image = cv2.imread(path)
        if image is None:
            raise OSError(f"Cannot read frame: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def process_image(self, image):
        ori_image = image.copy()
        h, w = image.shape[:2]
        scale = self.image_height / min(h, w)
        if max(h, w) * scale > self.image_width:
            scale = self.image_width / max(h, w)
        target_h = int(h * scale)
        target_w = int(w * scale)
        image = cv2.resize(image, (target_w, target_h))
        image = F.normalize(F.to_tensor(image), self.mean, self.std)
        # image = image.unsqueeze(0)
        return image, ori_image

    def __getitem__(self, item):
        image = self.load(self.image_paths[item])
        return self.process_image(image=image)

    def __len__(self):
        return len(self.image_paths)
