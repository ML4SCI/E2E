import math
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import seaborn as sns

from torchvision import datasets, transforms


TORCH_GEOM_AVAILABLE = True

torch.set_float32_matmul_precision("high")
sns.set_style("whitegrid")


class RotatedMNIST(Dataset):
    def __init__(
        self,
        root="./data",
        train=True,
        transform=None,
        target_transform=None,
        download=True,
        rotation_range=(-math.pi, math.pi),
    ):
        self.mnist = datasets.MNIST(root, train=train, download=download)
        self.transform = transform or transforms.ToTensor()
        self.target_transform = target_transform
        self.rotation_range = rotation_range

    def __len__(self):
        return len(self.mnist)

    def rotate_image(self, img_tensor, angle):
        """Rotate a single channel image tensor"""
        # Create rotation matrix
        theta = torch.tensor(
            [
                [math.cos(angle), -math.sin(angle), 0],
                [math.sin(angle), math.cos(angle), 0],
            ]
        )
        theta = theta.unsqueeze(0)

        # Create grid and apply rotation
        grid = F.affine_grid(theta, img_tensor.unsqueeze(0).size(), align_corners=False)
        rotated = F.grid_sample(img_tensor.unsqueeze(0), grid, align_corners=False)
        return rotated.squeeze(0)

    def __getitem__(self, idx):
        img, label = self.mnist[idx]
        img_tensor = self.transform(img)

        # Apply random rotation
        angle = np.random.uniform(*self.rotation_range)
        img_rotated = self.rotate_image(img_tensor, angle)

        oracle = img_tensor.pow(2).sum().sqrt()  # Simple invariant: image energy

        return img_rotated, oracle, label, angle


class UprightMNIST(Dataset):
    def __init__(self, root="./data", train=True):
        self.mnist = datasets.MNIST(
            root, train=train, download=True, transform=transforms.ToTensor()
        )

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        return self.mnist[idx]


class ImageSOSD(nn.Module):
    """SOSD for image data with CNN backbone"""

    def __init__(self, num_classes=10, latent_dim=32):
        super().__init__()

        # Learnable mask for 28x28 image (applied in feature space)
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14x14
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 7x7
        )

        self.feature_dim = 64 * 7 * 7
        self.mask_logits = nn.Parameter(torch.zeros(1, self.feature_dim))

        # Equivariant branch (preserves rotation info)
        self.E = nn.Sequential(
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

        self.I = nn.Sequential(
            nn.Linear(self.feature_dim, 128), nn.ReLU(), nn.Linear(128, latent_dim)
        )

        self.oracle_head = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim + 2, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + 2, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, self.feature_dim),
        )

        self.feature_to_image = nn.Sequential(
            nn.ConvTranspose2d(
                64, 32, 3, stride=2, padding=1, output_padding=1
            ),  # 14x14
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 1, 3, stride=2, padding=1, output_padding=1
            ),  # 28x28
            nn.Sigmoid(),
        )

    def split(self, features):
        m = torch.sigmoid(self.mask_logits).expand(features.size(0), -1)
        return features * m, features * (1 - m), m

    def forward(self, x):
        features = self.feature_extractor(x)
        features = features.view(features.size(0), -1)

        f_e, f_i, mask = self.split(features)

        z_e = self.E(f_e)  # Equivariant features
        z_i = self.I(f_i)  # Invariant features

        oracle = self.oracle_head(z_i).squeeze(1)
        combined = torch.cat([z_e, z_i], dim=1)
        logits = self.classifier(combined)

        recon_features = self.decoder(combined)
        recon_features = recon_features.view(-1, 64, 7, 7)
        recon = self.feature_to_image(recon_features)

        return z_e, z_i, oracle, recon, logits, mask
