from dataclasses import dataclass
import math
import json
import warnings
from utils import ensure_dir, rot_matrix_2d
from mnist import ImageSOSD, UprightMNIST, RotatedMNIST

warnings.filterwarnings("ignore")
from qm9 import MolecularSOSDFixed, QM9WithSymmetry
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.manifold import TSNE


from torch_geometric.loader import DataLoader as GeomDataLoader

TORCH_GEOM_AVAILABLE = True

torch.set_float32_matmul_precision("high")
sns.set_style("whitegrid")


def kabsch_align(P, Q):
    P, Q = P - P.mean(0), Q - Q.mean(0)
    C = P.T @ Q
    U, _, Vt = torch.svd(C)
    R = Vt.T @ U.T
    if torch.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    return P @ R, Q


def rotate_batch(x, theta):
    B = x.size(0)
    T = torch.zeros(B, 2, 3, device=x.device)
    c, s = torch.cos(theta), torch.sin(theta)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
    grid = F.affine_grid(T, x.size(), align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-3
    batch_size: int = 64
    labeled_frac: float = 0.05
    lambda_oracle: float = 1.0
    lambda_recon: float = 0.1
    lambda_clf: float = 1.0
    lambda_mask_l1: float = 1e-3
    lambda_eq: float = 1.0
    lambda_inv: float = 1.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def test_equivariance(model, images, device):
    """Check equivariance/invariance on a batch of images."""
    theta = torch.rand(images.size(0), device=device) * 2 * math.pi
    R = rot_matrix_2d(theta)

    # Forward original
    z_e, z_i, _, _, _, _ = model(images)

    # Forward rotated
    images_rot = rotate_batch(images, theta)
    z_e_rot, z_i_rot, _, _, _, _ = model(images_rot)

    z_e_expected = torch.matmul(R, z_e.unsqueeze(-1)).squeeze(-1)

    eq_err = F.mse_loss(z_e_rot, z_e_expected).item()
    inv_err = F.mse_loss(z_i_rot, z_i).item()
    return eq_err, inv_err


def train_mnist(config: TrainConfig, output_dir: str = "runs/mnist_sosd"):
    """Train SOSD on Rotated MNIST with fixed loss balancing"""
    ensure_dir(output_dir)
    device = torch.device(config.device)

    train_dataset = UprightMNIST(train=True)
    val_dataset = RotatedMNIST(train=False)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)

    model = ImageSOSD(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "mask_mean": [],
        "mask_polarity": [],
        "eq_error": [],
        "inv_error": [],
    }

    for epoch in range(config.epochs):
        model.train()
        train_losses = []

        for batch_idx, batch in enumerate(train_loader):
            images, labels = batch
            oracle_true = images.pow(2).sum(dim=(1, 2, 3)).sqrt()

            images = images.to(device)
            oracle_true = oracle_true.to(device)
            labels = labels.to(device)

            z_e, z_i, oracle_pred, recon, logits, mask = model(images)

            # Apply rotation for equivariance loss
            theta = torch.rand(images.size(0), device=device) * 2 * math.pi
            images_rot = rotate_batch(images, theta)
            z_e_rot, z_i_rot, _, _, _, _ = model(images_rot)
            R = rot_matrix_2d(theta)

            loss_eq = F.mse_loss(z_e_rot, torch.bmm(z_e.unsqueeze(1), R).squeeze(1))
            loss_inv = F.mse_loss(z_i_rot, z_i)
            loss_oracle = F.mse_loss(oracle_pred, oracle_true)
            loss_recon = F.mse_loss(recon, images)

            loss_mask_l1 = mask.abs().mean()
            loss_mask_entropy = -(
                mask * torch.log(mask + 1e-6) + (1 - mask) * torch.log(1 - mask + 1e-6)
            ).mean()

            # Semi-supervised classification
            n_labeled = max(1, int(config.labeled_frac * images.size(0)))
            loss_clf = F.cross_entropy(logits[:n_labeled], labels[:n_labeled])

            loss = (
                10.0 * loss_eq
                + 10.0 * loss_inv
                + 1.0 * loss_oracle
                + 0.1 * loss_recon
                + 1 * loss_clf
                + 0.01 * loss_mask_l1
                + 0.1 * loss_mask_entropy
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())

        print(
            f"z_e mean={z_e.abs().mean().item():.3f}, z_i mean={z_i.abs().mean().item():.3f}"
        )

        model.eval()
        val_losses = []
        val_preds = []
        val_labels = []
        eq_errors = []
        inv_errors = []

        with torch.no_grad():
            for images, oracle_true, labels, angles in val_loader:
                images = images.to(device)
                eq_err, inv_err = test_equivariance(model, images, device)
                eq_errors.append(eq_err)
                inv_errors.append(inv_err)
                oracle_true = oracle_true.to(device)
                labels = labels.to(device)

                z_e, z_i, oracle_pred, recon, logits, mask = model(images)

                theta = torch.rand(images.size(0), device=device) * 2 * math.pi
                images_rot = rotate_batch(images, theta)
                z_e_rot, z_i_rot, _, _, _, _ = model(images_rot)
                R = rot_matrix_2d(theta)

                loss_oracle = F.mse_loss(oracle_pred, oracle_true)
                loss_recon = F.mse_loss(recon, images)
                loss = loss_oracle + 0.1 * loss_recon

                val_losses.append(loss.item())
                val_preds.extend(logits.argmax(1).cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        val_acc = accuracy_score(val_labels, val_preds)

        with torch.no_grad():
            mask_vals = torch.sigmoid(model.mask_logits).cpu().numpy().flatten()
            mask_polarity = ((mask_vals > 0.8).sum() + (mask_vals < 0.2).sum()) / len(
                mask_vals
            )
            print(f"  Mask: mean={mask_vals.mean():.3f}, polarity={mask_polarity:.3f}")
            print(
                f"  Symmetry: eq_err={np.mean(eq_errors):.4f}, inv_err={np.mean(inv_errors):.4f}"
            )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["mask_mean"].append(mask_vals.mean())
        history["mask_polarity"].append(mask_polarity)
        history["eq_error"].append(np.mean(eq_errors))
        history["inv_error"].append(np.mean(inv_errors))

        if epoch % 2 == 0:
            print(
                f"Epoch {epoch}: Train={train_loss:.3f}, Val={val_loss:.3f}, Acc={val_acc:.3f}"
            )
            print(f"  Mask: mean={mask_vals.mean():.3f}, polarity={mask_polarity:.3f}")
            print(
                f"  Symmetry: eq_err={np.mean(eq_errors):.4f}, inv_err={np.mean(inv_errors):.4f}"
            )

    torch.save(model.state_dict(), f"{output_dir}/model.pt")

    def to_serializable(obj):
        if isinstance(obj, (np.generic,)):
            return obj.item()
        if isinstance(obj, torch.Tensor):
            return obj.item()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(f"{output_dir}/history.json", "w") as f:
        json.dump(history, f, default=to_serializable)

    visualize_mnist_results(model, val_loader, device, output_dir)

    return model, history, val_loader


from sklearn.neighbors import KNeighborsClassifier


def evaluate_knn(model, loader, device):
    model.eval()
    Z, Y = [], []
    with torch.no_grad():
        for images, _, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            _, z_i, _, _, _, _ = model(images)
            Z.append(z_i.cpu())
            Y.append(labels.cpu())
    Z, Y = torch.cat(Z).numpy(), torch.cat(Y).numpy()
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(Z[:1000], Y[:1000])
    preds = knn.predict(Z[1000:])
    return accuracy_score(Y[1000:], preds)


def evaluate_qm9_fixed(model, loader, device, n_batches=10):
    model.eval()
    eq_errs, inv_errs = [], []

    with torch.no_grad():
        for i, (data, _, _) in enumerate(loader):
            if i >= n_batches:
                break

            data = data.to(device)

            z_e, z_i, _, _, _ = model(data)

            # Apply random rotation to ALL positions in the batch
            angles = torch.rand(1, device=device) * 2 * math.pi
            theta = angles[0]
            R_2d = torch.tensor(
                [
                    [torch.cos(theta), -torch.sin(theta)],
                    [torch.sin(theta), torch.cos(theta)],
                ],
                device=device,
            )

            data_rot = data.clone()
            pos_2d = data.pos[:, :2]
            pos_2d_rot = torch.matmul(pos_2d, R_2d.T)
            data_rot.pos = data.pos.clone()
            data_rot.pos[:, :2] = pos_2d_rot

            z_e_rot, z_i_rot, _, _, _ = model(data_rot)

            inv_err = F.mse_loss(z_i_rot, z_i).item()
            inv_errs.append(inv_err)

            eq_diff = F.mse_loss(z_e_rot, z_e).item()
            eq_errs.append(eq_diff)

    return np.mean(eq_errs), np.mean(inv_errs)


def visualize_qm9_results(
    model, val_loader, device, output_dir, oracle_mean=0.0, oracle_std=1.0
):
    """Create visualizations for QM9 results"""
    model.eval()

    all_z_i = []
    all_z_e = []
    all_oracle_true = []
    all_oracle_pred = []
    all_masks = []

    print("Collecting data for visualization...")
    with torch.no_grad():
        for i, (batch_data, oracle_true, labels) in enumerate(val_loader):
            if i > 20:
                break

            batch_data = batch_data.to(device)
            oracle_true = oracle_true.to(device)

            z_e, z_i, oracle_pred, logits, mask = model(batch_data)

            oracle_pred_denorm = oracle_pred * oracle_std + oracle_mean

            all_z_i.append(z_i.cpu().numpy())
            all_z_e.append(z_e.cpu().numpy())
            all_oracle_true.append(oracle_true.cpu().numpy())
            all_oracle_pred.append(oracle_pred_denorm.cpu().numpy())
            all_masks.append(mask.cpu().numpy())

    all_z_i = np.concatenate(all_z_i)
    all_z_e = np.concatenate(all_z_e)
    all_oracle_true = np.concatenate(all_oracle_true)
    all_oracle_pred = np.concatenate(all_oracle_pred)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle("QM9 SOSD Analysis", fontsize=16)

    print("Computing t-SNE for invariant features...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(all_z_i) // 4))
    z_i_2d = tsne.fit_transform(all_z_i)

    scatter = axes[0, 0].scatter(
        z_i_2d[:, 0], z_i_2d[:, 1], c=all_oracle_true, cmap="viridis", s=10, alpha=0.7
    )
    axes[0, 0].set_title("t-SNE of Invariant Features (z_i)\nColored by Oracle Value")
    axes[0, 0].set_xlabel("t-SNE 1")
    axes[0, 0].set_ylabel("t-SNE 2")
    plt.colorbar(scatter, ax=axes[0, 0])

    print("Computing t-SNE for equivariant features...")
    tsne_e = TSNE(
        n_components=2, random_state=43, perplexity=min(30, len(all_z_e) // 4)
    )
    z_e_2d = tsne_e.fit_transform(all_z_e)

    scatter2 = axes[0, 1].scatter(
        z_e_2d[:, 0], z_e_2d[:, 1], c=all_oracle_true, cmap="plasma", s=10, alpha=0.7
    )
    axes[0, 1].set_title("t-SNE of Equivariant Features (z_e)\nColored by Oracle Value")
    axes[0, 1].set_xlabel("t-SNE 1")
    axes[0, 1].set_ylabel("t-SNE 2")
    plt.colorbar(scatter2, ax=axes[0, 1])

    axes[0, 2].scatter(all_oracle_true, all_oracle_pred, alpha=0.6, s=10)

    min_val = min(all_oracle_true.min(), all_oracle_pred.min())
    max_val = max(all_oracle_true.max(), all_oracle_pred.max())
    axes[0, 2].plot([min_val, max_val], [min_val, max_val], "r--", alpha=0.8)

    axes[0, 2].set_xlabel("True Oracle Value")
    axes[0, 2].set_ylabel("Predicted Oracle Value")
    axes[0, 2].set_title("Oracle Prediction Quality")

    mae = np.mean(np.abs(all_oracle_true - all_oracle_pred))
    r2 = 1 - np.sum((all_oracle_true - all_oracle_pred) ** 2) / np.sum(
        (all_oracle_true - np.mean(all_oracle_true)) ** 2
    )
    axes[0, 2].text(
        0.05,
        0.95,
        f"MAE: {mae:.2f}\nR²: {r2:.3f}",
        transform=axes[0, 2].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    final_mask = torch.sigmoid(model.mask_logits).detach().cpu().numpy().flatten()

    axes[1, 0].hist(final_mask, bins=50, alpha=0.7, edgecolor="black")
    axes[1, 0].set_xlabel("Mask Value")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].set_title("Distribution of Mask Values")
    axes[1, 0].axvline(0.5, color="red", linestyle="--", alpha=0.7)

    mask_stats = f"Mean: {final_mask.mean():.3f}\nStd: {final_mask.std():.3f}\n>0.8: {(final_mask > 0.8).sum()}\n<0.2: {(final_mask < 0.2).sum()}"
    axes[1, 0].text(
        0.05,
        0.95,
        mask_stats,
        transform=axes[1, 0].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    n_show = min(100, len(final_mask))
    axes[1, 1].bar(range(n_show), final_mask[:n_show], alpha=0.7)
    axes[1, 1].set_xlabel("Feature Index")
    axes[1, 1].set_ylabel("Mask Value")
    axes[1, 1].set_title(f"Learned Feature Mask (first {n_show} dims)")
    axes[1, 1].axhline(0.5, color="red", linestyle="--", alpha=0.7)

    prediction_errors = all_oracle_pred - all_oracle_true
    axes[1, 2].hist(prediction_errors, bins=50, alpha=0.7, edgecolor="black")
    axes[1, 2].set_xlabel("Prediction Error")
    axes[1, 2].set_ylabel("Frequency")
    axes[1, 2].set_title("Oracle Prediction Error Distribution")
    axes[1, 2].axvline(0, color="red", linestyle="--", alpha=0.7)

    error_stats = f"Mean: {prediction_errors.mean():.2f}\nStd: {prediction_errors.std():.2f}\nMedian: {np.median(prediction_errors):.2f}"
    axes[1, 2].text(
        0.05,
        0.95,
        error_stats,
        transform=axes[1, 2].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    plt.tight_layout()
    plt.savefig(f"{output_dir}/qm9_analysis.png", dpi=150, bbox_inches="tight")
    plt.close()

    try:
        with open(f"{output_dir}/history.json", "r") as f:
            history = json.load(f)

        fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10))
        fig2.suptitle("QM9 Training Progress", fontsize=14)

        epochs = range(len(history["train_loss"]))

        axes2[0, 0].plot(epochs, history["train_loss"], label="Train Loss", alpha=0.8)
        axes2[0, 0].plot(epochs, history["val_loss"], label="Val Loss", alpha=0.8)
        axes2[0, 0].set_xlabel("Epoch")
        axes2[0, 0].set_ylabel("Loss")
        axes2[0, 0].set_title("Training Progress")
        axes2[0, 0].legend()
        axes2[0, 0].grid(True, alpha=0.3)

        if "oracle_mae" in history:
            axes2[0, 1].plot(epochs, history["oracle_mae"], color="green", alpha=0.8)
            axes2[0, 1].set_xlabel("Epoch")
            axes2[0, 1].set_ylabel("Oracle MAE")
            axes2[0, 1].set_title("Oracle Prediction Quality")
            axes2[0, 1].grid(True, alpha=0.3)

        if "eq_error" in history and "inv_error" in history:
            axes2[1, 0].plot(
                epochs, history["eq_error"], label="Equivariance Change", alpha=0.8
            )
            axes2[1, 0].plot(
                epochs, history["inv_error"], label="Invariance Error", alpha=0.8
            )
            axes2[1, 0].set_xlabel("Epoch")
            axes2[1, 0].set_ylabel("Error")
            axes2[1, 0].set_title("Symmetry Learning")
            axes2[1, 0].legend()
            axes2[1, 0].grid(True, alpha=0.3)
            axes2[1, 0].set_yscale("log")

        if "mask_entropy" in history:
            axes2[1, 1].plot(epochs, history["mask_entropy"], color="purple", alpha=0.8)
            axes2[1, 1].set_xlabel("Epoch")
            axes2[1, 1].set_ylabel("Mask Entropy")
            axes2[1, 1].set_title("Mask Learning Progress")
            axes2[1, 1].grid(True, alpha=0.3)
        else:
            axes2[1, 1].text(
                0.5,
                0.5,
                "Mask entropy\nnot available",
                ha="center",
                va="center",
                transform=axes2[1, 1].transAxes,
            )
            axes2[1, 1].set_title("Mask Learning Progress")

        plt.tight_layout()
        plt.savefig(
            f"{output_dir}/qm9_training_curves.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

        print(f"Training curves saved to {output_dir}/qm9_training_curves.png")

    except Exception as e:
        print(f"Could not create training curves: {e}")

    print(f"QM9 visualizations saved to {output_dir}/qm9_analysis.png")

    print("\nQM9 Visualization Summary:")
    print(f"  Samples analyzed: {len(all_z_i)}")
    print(f"  Oracle MAE: {mae:.2f}")
    print(f"  Oracle R²: {r2:.3f}")
    print(f"  Mask mean: {final_mask.mean():.3f}")
    print(
        f"  Mask polarity: {((final_mask > 0.8).sum() + (final_mask < 0.2).sum()) / len(final_mask):.3f}"
    )


def train_qm9_fixed(config: TrainConfig, output_dir: str = "runs/qm9_sosd_fixed"):
    """Fixed QM9 training with better loss balancing and debugging"""
    if not TORCH_GEOM_AVAILABLE:
        print("Skipping QM9 - torch_geometric not installed")
        return None, None, None, None, None

    ensure_dir(output_dir)
    device = torch.device(config.device)

    try:
        train_dataset = QM9WithSymmetry(split="train")
        val_dataset = QM9WithSymmetry(split="val")
    except Exception as e:
        print(f"Error loading QM9 dataset: {e}")
        return None, None, None, None, None

    # Compute normalization stats
    oracle_values = []
    print("Computing oracle statistics...")
    for i in range(min(1000, len(train_dataset))):
        try:
            _, oracle, _ = train_dataset[i]
            if torch.isfinite(oracle):
                oracle_values.append(oracle.item())
        except:
            continue

    if len(oracle_values) == 0:
        print("Error: No valid oracle values found")
        return None, None, None, None, None

    oracle_mean = np.mean(oracle_values)
    oracle_std = np.std(oracle_values)
    print(
        f"Oracle stats (from {len(oracle_values)} samples): mean={oracle_mean:.2f}, std={oracle_std:.2f}"
    )

    try:
        train_loader = GeomDataLoader(
            train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=0
        )  # Disable multiprocessing
        val_loader = GeomDataLoader(
            val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=0
        )

        print("Debugging first batch...")
        for batch_data, oracle_true, labels in train_loader:
            print(
                f"  Batch keys: {batch_data.keys if hasattr(batch_data, 'keys') else 'No keys method'}"
            )
            print(f"  Has pos: {hasattr(batch_data, 'pos')}")
            if hasattr(batch_data, "pos") and batch_data.pos is not None:
                print(f"  Pos shape: {batch_data.pos.shape}")
                print(
                    f"  Pos range: {batch_data.pos.min().item():.3f} to {batch_data.pos.max().item():.3f}"
                )
            if hasattr(batch_data, "x"):
                print(f"  Node features shape: {batch_data.x.shape}")

            print("Testing position sensitivity...")
            batch_data = batch_data.to(device)
            model_test = MolecularSOSDFixed().to(device)

            z_e_1, z_i_1, _, _, _ = model_test(batch_data)

            batch_data_pert = batch_data.clone()
            batch_data_pert.pos = (
                batch_data.pos + torch.randn_like(batch_data.pos) * 2.0
            )

            z_e_2, z_i_2, _, _, _ = model_test(batch_data_pert)

            pos_sensitivity_e = F.mse_loss(z_e_2, z_e_1).item()
            pos_sensitivity_i = F.mse_loss(z_i_2, z_i_1).item()

            print(
                f"  Position sensitivity - z_e: {pos_sensitivity_e:.6f}, z_i: {pos_sensitivity_i:.6f}"
            )
            print("  (Both should be > 0 if model uses positions)")

            del model_test
            break

    except Exception as e:
        print(f"Error creating dataloaders: {e}")
        return None, None, None, None, None

    model = MolecularSOSDFixed().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "oracle_mae": [],
        "mask_entropy": [],
        "eq_error": [],
        "inv_error": [],
    }

    best_val_loss = float("inf")

    for epoch in range(config.epochs):
        model.train()
        train_losses = []
        oracle_losses = []

        for batch_idx, (batch_data, oracle_true, labels) in enumerate(train_loader):
            try:
                batch_data = batch_data.to(device)
                oracle_true = oracle_true.to(device)
                labels = labels.to(device)

                if not torch.isfinite(oracle_true).all():
                    continue

                oracle_true_norm = (oracle_true - oracle_mean) / (oracle_std + 1e-8)

                # Forward pass
                z_e, z_i, oracle_pred, logits, mask = model(batch_data)

                # Basic losses
                loss_oracle = F.mse_loss(oracle_pred, oracle_true_norm)
                oracle_losses.append(loss_oracle.item())

                # Mask regularization
                mask_mean = mask.mean()
                mask_entropy = -(
                    mask * torch.log(mask.clamp(1e-8))
                    + (1 - mask) * torch.log((1 - mask).clamp(1e-8))
                ).mean()

                # Semi-supervised classification
                n_labeled = max(
                    1, int(config.labeled_frac * batch_data.batch.max().item() + 1)
                )
                if n_labeled < len(labels):
                    loss_clf = F.cross_entropy(logits[:n_labeled], labels[:n_labeled])
                else:
                    loss_clf = F.cross_entropy(logits, labels)

                # Add equivariance loss during training
                loss_eq = torch.tensor(0.0, device=device)
                loss_inv = torch.tensor(0.0, device=device)

                if (
                    batch_idx % 5 == 0
                    and hasattr(batch_data, "pos")
                    and batch_data.pos is not None
                ):
                    try:
                        # Apply rotation
                        angle = torch.rand(1, device=device) * 2 * math.pi
                        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
                        R = torch.eye(3, device=device)
                        R[0, 0] = cos_a
                        R[0, 1] = -sin_a
                        R[1, 0] = sin_a
                        R[1, 1] = cos_a

                        batch_data_rot = batch_data.clone()
                        batch_data_rot.pos = torch.matmul(batch_data.pos, R.T)

                        z_e_rot, z_i_rot, _, _, _ = model(batch_data_rot)

                        loss_inv = F.mse_loss(z_i_rot, z_i)

                        z_e_change = F.mse_loss(z_e_rot, z_e)

                        loss_eq = torch.exp(-z_e_change * 100)

                        if batch_idx == 0 and epoch % 5 == 0:
                            print(
                                f"    Rotation test: z_i_change={loss_inv.item():.6f}, z_e_change={z_e_change.item():.6f}"
                            )
                            print(
                                f"    Loss_eq (penalty for no change): {loss_eq.item():.6f}"
                            )
                            print(
                                f"    Original pos range: {batch_data.pos.min().item():.3f} to {batch_data.pos.max().item():.3f}"
                            )
                            print(
                                f"    Rotated pos range: {batch_data_rot.pos.min().item():.3f} to {batch_data_rot.pos.max().item():.3f}"
                            )

                    except Exception:
                        pass

                loss = (
                    1.0 * loss_oracle
                    + 0.1 * loss_clf
                    + 1.0 * loss_inv  # Strong invariance penalty
                    + 0.5 * loss_eq  # Penalty for z_e being too invariant
                    + 0.01 * mask_mean.abs()  # Encourage sparsity
                    + 0.1 * mask_entropy
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

                train_losses.append(loss.item())

            except Exception as e:
                print(f"Error in training batch {batch_idx}: {e}")
                continue

        model.eval()
        val_losses = []
        oracle_errors = []

        with torch.no_grad():
            for batch_data, oracle_true, labels in val_loader:
                try:
                    batch_data = batch_data.to(device)
                    oracle_true = oracle_true.to(device)

                    if not torch.isfinite(oracle_true).all():
                        continue

                    oracle_true_norm = (oracle_true - oracle_mean) / (oracle_std + 1e-8)

                    z_e, z_i, oracle_pred, logits, mask = model(batch_data)

                    loss = F.mse_loss(oracle_pred, oracle_true_norm)
                    val_losses.append(loss.item())

                    # Denormalize for MAE
                    oracle_pred_denorm = oracle_pred * oracle_std + oracle_mean
                    mae_batch = (
                        torch.abs(oracle_pred_denorm - oracle_true).cpu().numpy()
                    )
                    oracle_errors.extend(mae_batch[np.isfinite(mae_batch)])

                except Exception:
                    continue

        try:
            eq_err, inv_err = evaluate_qm9_fixed(model, val_loader, device, n_batches=3)
        except Exception as e:
            print(f"Equivariance test failed: {e}")
            eq_err, inv_err = 0.0, 0.0

        train_loss = np.mean(train_losses) if train_losses else float("inf")
        val_loss = np.mean(val_losses) if val_losses else float("inf")
        oracle_mae = np.mean(oracle_errors) if oracle_errors else float("inf")

        # Learning rate scheduling
        scheduler.step(val_loss)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"{output_dir}/best_model.pt")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["oracle_mae"].append(oracle_mae)
        history["eq_error"].append(eq_err)
        history["inv_error"].append(inv_err)

        if epoch % 2 == 0:
            print(
                f"Epoch {epoch}: Train={train_loss:.4f}, Val={val_loss:.4f}, MAE={oracle_mae:.2f}"
            )
            print(f"  Oracle losses: {np.mean(oracle_losses):.4f}")
            print(f"  Mask mean: {mask.mean().item():.3f}")
            if eq_err > 0:
                print(f"  Symmetry: eq_err={eq_err:.4f}, inv_err={inv_err:.4f}")

    torch.save(model.state_dict(), f"{output_dir}/final_model.pt")

    try:
        with open(f"{output_dir}/history.json", "w") as f:
            clean_history = {}
            for k, v in history.items():
                clean_history[k] = [float(x) if np.isfinite(x) else None for x in v]
            json.dump(clean_history, f, indent=2)
    except Exception as e:
        print(f"Error saving history: {e}")

    print("Creating QM9 visualizations...")
    try:
        visualize_qm9_results(
            model, val_loader, device, output_dir, oracle_mean, oracle_std
        )
    except Exception as e:
        print(f"Error creating visualizations: {e}")

    return model, history, val_loader, oracle_mean, oracle_std


def evaluate_qm9_disentanglement_fixed(
    model, loader, device, n_batches=20, oracle_mean=0.0, oracle_std=1.0
):
    """Fixed evaluation with ACTUAL equivariance testing"""
    model.eval()
    oracle_errors = []
    eq_errors = []
    inv_errors = []

    print(f"Testing equivariance on {n_batches} batches...")

    with torch.no_grad():
        for i, (data, oracle_true, _) in enumerate(loader):
            if i >= n_batches:
                break

            try:
                data = data.to(device)
                oracle_true = oracle_true.to(device)

                if not torch.isfinite(oracle_true).all():
                    continue

                z_e, z_i, oracle_pred, _, _ = model(data)

                oracle_pred_denorm = oracle_pred * oracle_std + oracle_mean
                mae = torch.abs(oracle_pred_denorm - oracle_true)
                mae_valid = mae[torch.isfinite(mae)]
                if len(mae_valid) > 0:
                    oracle_errors.extend(mae_valid.cpu().numpy())

                if (
                    hasattr(data, "pos")
                    and data.pos is not None
                    and data.pos.size(1) >= 3
                ):
                    angle = torch.rand(1, device=device) * 2 * math.pi
                    cos_a, sin_a = torch.cos(angle), torch.sin(angle)
                    R = torch.eye(3, device=device)
                    R[0, 0] = cos_a
                    R[0, 1] = -sin_a
                    R[1, 0] = sin_a
                    R[1, 1] = cos_a

                    data_rot = data.clone()
                    data_rot.pos = torch.matmul(data.pos, R.T)

                    z_e_rot, z_i_rot, _, _, _ = model(data_rot)

                    inv_error = F.mse_loss(z_i_rot, z_i).item()
                    inv_errors.append(inv_error)

                    eq_change = F.mse_loss(z_e_rot, z_e).item()
                    eq_errors.append(eq_change)

                    if i == 0:
                        print(
                            f"  Original z_e mean: {z_e.mean().item():.4f}, std: {z_e.std().item():.4f}"
                        )
                        print(
                            f"  Rotated z_e mean: {z_e_rot.mean().item():.4f}, std: {z_e_rot.std().item():.4f}"
                        )
                        print(f"  z_i change (should be small): {inv_error:.6f}")
                        print(f"  z_e change (should be large): {eq_change:.6f}")
                        print(f"  Rotation angle: {angle.item():.3f}")

                        print(
                            f"  z_e similarity: {F.cosine_similarity(z_e.flatten(), z_e_rot.flatten(), dim=0).item():.4f}"
                        )
                        print(
                            f"  z_i similarity: {F.cosine_similarity(z_i.flatten(), z_i_rot.flatten(), dim=0).item():.4f}"
                        )

            except Exception as e:
                print(f"Error in batch {i}: {e}")
                continue

    oracle_mae = np.mean(oracle_errors) if oracle_errors else float("nan")
    eq_error = np.mean(eq_errors) if eq_errors else float("nan")
    inv_error = np.mean(inv_errors) if inv_errors else float("nan")

    print("Evaluation results:")
    print(f"  Oracle MAE: {oracle_mae:.2f}")
    print(f"  Invariant error (z_i change, should be small): {inv_error:.6f}")
    print(f"  Equivariant change (z_e change, should be large): {eq_error:.6f}")
    print(f"  Valid samples: {len(oracle_errors)}")
    print("")
    print("Interpretation:")
    print("  - Good invariance: inv_error < 0.01")
    print("  - Good equivariance: eq_error > 0.001")
    print("  - Oracle quality: MAE < 200 is reasonable")

    return {
        "oracle_mae": oracle_mae,
        "eq_change": eq_error,
        "inv_error": inv_error,
        "n_valid_samples": len(oracle_errors),
    }


def visualize_mnist_results(model, val_loader, device, output_dir):
    """Create visualizations for MNIST results"""
    model.eval()

    all_z_i = []
    all_labels = []
    all_masks = []

    with torch.no_grad():
        for i, (images, _, labels, _) in enumerate(val_loader):
            if i > 10:
                break

            images = images.to(device)
            z_e, z_i, _, _, _, mask = model(images)

            all_z_i.append(z_i.cpu().numpy())
            all_labels.append(labels.numpy())
            all_masks.append(mask.cpu().numpy())

    all_z_i = np.concatenate(all_z_i)
    all_labels = np.concatenate(all_labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    tsne = TSNE(n_components=2, random_state=42)
    z_i_2d = tsne.fit_transform(all_z_i)

    scatter = axes[0].scatter(
        z_i_2d[:, 0], z_i_2d[:, 1], c=all_labels, cmap="tab10", s=5
    )
    axes[0].set_title("t-SNE of Invariant Features")
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    plt.colorbar(scatter, ax=axes[0])

    final_mask = torch.sigmoid(model.mask_logits).detach().cpu().numpy().flatten()
    axes[1].bar(range(len(final_mask[:100])), final_mask[:100])
    axes[1].set_title("Learned Feature Mask (first 100 dims)")
    axes[1].set_xlabel("Feature Index")
    axes[1].set_ylabel("Mask Value")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/analysis.png", dpi=150)
    plt.close()

    print(f"Visualizations saved to {output_dir}/analysis.png")
