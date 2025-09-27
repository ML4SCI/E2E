import warnings

warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import seaborn as sns


from torch_geometric.datasets import QM9
from torch_geometric.nn import global_mean_pool

TORCH_GEOM_AVAILABLE = True

torch.set_float32_matmul_precision("high")
sns.set_style("whitegrid")


class QM9WithSymmetry(Dataset):
    def __init__(self, root="./data", split="train", target_idx=7, transform=None):
        """
        QM9 dataset wrapper for SOSD
        target_idx: which QM9 property to use as oracle (default 7 = atomization energy)
        """
        self.dataset = QM9(root=root, transform=transform)

        n = len(self.dataset)
        n_train = 110000
        n_val = 10000

        if split == "train":
            self.indices = list(range(n_train))
        elif split == "val":
            self.indices = list(range(n_train, n_train + n_val))
        else:
            self.indices = list(range(n_train + n_val, n))

        self.target_idx = target_idx

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        data = self.dataset[self.indices[idx]]

        oracle = data.y[0, self.target_idx]

        median = data.y[:, self.target_idx].median()
        label = (oracle > median).long()

        return data, oracle, label


if TORCH_GEOM_AVAILABLE:
    from torch_geometric.nn import global_mean_pool

    class MolecularSOSDFixed(nn.Module):
        """SOSD for molecular graphs that uses 3D coordinates"""

        def __init__(self, num_features=11, num_classes=2, latent_dim=32):
            super().__init__()

            from torch_geometric.nn import GCNConv

            self.node_encoder = nn.Sequential(
                nn.Linear(num_features + 3, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
            )

            self.conv1 = GCNConv(64, 128)
            self.conv2 = GCNConv(128, 256)

            self.pos_encoder = nn.Sequential(
                nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 32)
            )

            self.feature_dim = 288
            self.mask_logits = nn.Parameter(torch.randn(1, self.feature_dim) * 0.1)

            self.E = nn.Sequential(
                nn.Linear(self.feature_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 3),
            )

            self.I = nn.Sequential(
                nn.Linear(self.feature_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, latent_dim),
            )

            self.oracle_head = nn.Sequential(
                nn.Linear(latent_dim, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1)
            )

            self.classifier = nn.Sequential(
                nn.Linear(latent_dim + 3, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, num_classes),
            )

            self._init_weights()

        def _init_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def split(self, features):
            m = torch.sigmoid(self.mask_logits * 2.0)
            m = m.expand(features.size(0), -1)
            return features * m, features * (1 - m), m

        def forward(self, data):
            x, edge_index, batch = data.x, data.edge_index, data.batch
            pos = (
                data.pos
                if hasattr(data, "pos") and data.pos is not None
                else torch.zeros(x.size(0), 3, device=x.device)
            )

            node_pos_features = torch.cat([x, pos], dim=1)
            h = self.node_encoder(node_pos_features)

            h = F.relu(self.conv1(h, edge_index))
            h = F.relu(self.conv2(h, edge_index))

            # Global pooling of node features
            h_graph = global_mean_pool(h, batch)

            pos_graph = global_mean_pool(self.pos_encoder(pos), batch)

            combined_features = torch.cat([h_graph, pos_graph], dim=1)

            # Split features
            f_e, f_i, mask = self.split(combined_features)

            # Process branches
            z_e = self.E(f_e)
            z_i = self.I(f_i)

            oracle = self.oracle_head(z_i).squeeze(-1)
            combined = torch.cat([z_e, z_i], dim=1)
            logits = self.classifier(combined)

            return z_e, z_i, oracle, logits, mask
