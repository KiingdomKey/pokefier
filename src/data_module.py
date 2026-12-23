import os
import PIL

import torch
from torch.utils.data import Dataset
from einops import rearrange
import lightning.pytorch as pl

import torchvision
from torchvision.transforms import v2, InterpolationMode





class PokemonDataset(Dataset):

    def __init__(self, data_path: str, img_size: tuple[int, int] = (256,256)):
        self.data_path = data_path
        self.image_names = []
        self.index_to_image = {}
        self.load_transforms = v2.Compose([
            v2.ToImage(),
            v2.Resize(img_size),
            v2.ToDtype(torch.float32, scale=True) #
        ])

        self.transforms = v2.Compose([
            v2.ColorJitter(0.5, 0.5, 0.5, 0.5),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomAffine(degrees=30, shear=30),
            v2.RandomPerspective(),
            v2.RandomResizedCrop(img_size, scale=(0.1, 0.4)),
        ])

        # Other useful ones to look at: RandomApply, RandomRotation, both random flips, gaussian blur
        # Important for CL: RandomCrop or RandomResizedCrop

        for file in os.listdir(data_path):

            self.image_names.append(file)

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        if idx in self.index_to_image:
            return (self.transforms(self.index_to_image[idx]), self.transforms(self.index_to_image[idx]))
        else:
            path = os.path.join(self.data_path, self.image_names[idx])
            img = PIL.Image.open(path).convert("RGB")
            img = self.load_transforms(img)
            self.index_to_image[idx] = img
            return (self.transforms(img), self.transforms(img))
        



class DataModule(pl.LightningDataModule):

    def __init__(self,
                 data_path: str,
                 batch_size: int = 64,
                 img_size: tuple[int, int] = (256, 256),
                 num_workers: int = 0,
                 **kwargs):
        super().__init__(**kwargs)

        self.data_path = data_path
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.dataset = PokemonDataset(data_path=data_path, img_size=img_size)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.dataset,
                                           batch_size=self.batch_size,
                                           num_workers=self.num_workers,
                                           shuffle=True,
                                           persistent_workers=True if self.num_workers > 0 else False)