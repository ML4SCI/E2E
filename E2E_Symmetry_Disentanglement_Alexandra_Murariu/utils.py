import os
import warnings

warnings.filterwarnings("ignore")

import torch
import seaborn as sns


TORCH_GEOM_AVAILABLE = True

torch.set_float32_matmul_precision("high")
sns.set_style("whitegrid")


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)
    return p


def to_device(*t, device=None):
    return [x.to(device) for x in t]


def rot_matrix_2d(theta: torch.Tensor):
    """2D rotation matrix"""
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def rot_matrix_3d(alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor):
    """3D rotation matrix from Euler angles"""
    # Rotation around x, y, z axes
    ca, sa = torch.cos(alpha), torch.sin(alpha)
    cb, sb = torch.cos(beta), torch.sin(beta)
    cg, sg = torch.cos(gamma), torch.sin(gamma)

    # Combined rotation matrix
    R = torch.zeros(alpha.shape[0], 3, 3, device=alpha.device)
    R[:, 0, 0] = cb * cg
    R[:, 0, 1] = sa * sb * cg - ca * sg
    R[:, 0, 2] = ca * sb * cg + sa * sg
    R[:, 1, 0] = cb * sg
    R[:, 1, 1] = sa * sb * sg + ca * cg
    R[:, 1, 2] = ca * sb * sg - sa * cg
    R[:, 2, 0] = -sb
    R[:, 2, 1] = sa * cb
    R[:, 2, 2] = ca * cb
    return R
