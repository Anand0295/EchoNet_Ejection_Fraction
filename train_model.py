"""Train and evaluate R(2+1)D-18 on echocardiogram videos to predict Ejection Fraction (%)."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision
from torchvision.models.video import R2Plus1D_18_Weights

from preprocessing import (
    _resolve_video_path,
    compute_channel_stats,
    ensure_echonet_data,
    load_video,
    normalize,
    sample_clip,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = ARTIFACTS_DIR / "echonet_ef_bundle.pkl"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # 3D video convolutions (R(2+1)D) can hang Apple Metal command buffers; CPU is stable.
    return torch.device("cpu")


class EchoVideoDataset(Dataset):
    """Samples 32-frame strided clips (every 2nd frame) with channel normalization."""

    def __init__(
        self,
        df: pd.DataFrame,
        video_dir: str | Path,
        mean: np.ndarray,
        std: np.ndarray,
        clip_length: int = 32,
        period: int = 2,
        random_start: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.video_dir = Path(video_dir)
        self.mean = mean
        self.std = std
        self.clip_length = clip_length
        self.period = period
        self.random_start = random_start
        self.rng = np.random.default_rng(42)
        self._cache = [load_video(_resolve_video_path(self.video_dir, f)) for f in self.df["FileName"]]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        vid = self._cache[idx]
        span = (self.clip_length - 1) * self.period + 1
        max_start = max(vid.shape[1] - span, 0)
        start = int(self.rng.integers(0, max_start + 1)) if (self.random_start and max_start > 0) else 0
        clip = sample_clip(vid, start=start, length=self.clip_length, period=self.period)
        clip = normalize(clip, self.mean, self.std)
        ef = np.float32(self.df.iloc[idx]["EF"])
        return torch.from_numpy(clip).float(), torch.tensor(ef, dtype=torch.float32)


class EchoNetR2Plus1D(torch.nn.Module):
    """Pretrained Kinetics-400 R(2+1)D-18 video CNN adapted for Ejection Fraction (%) regression."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None
        self.net = torchvision.models.video.r2plus1d_18(weights=weights)
        self.net.fc = torch.nn.Linear(self.net.fc.in_features, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def predict_ef(
    model: torch.nn.Module,
    video: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device | None = None,
    n_clips: int = 5,
    clip_length: int = 32,
    period: int = 2,
) -> float:
    """Predict Ejection Fraction (%) across multiple clips per video and average them."""
    device = device or torch.device("cpu")
    t = video.shape[1]
    span = (clip_length - 1) * period + 1
    starts = np.linspace(0, max(t - span, 0), n_clips).astype(int)
    clips = np.stack([sample_clip(video, int(s), length=clip_length, period=period) for s in starts])
    clips_norm = normalize(clips, mean, std)
    with torch.no_grad():
        preds = model(torch.from_numpy(clips_norm).to(device).float()).squeeze(-1).cpu().numpy()
    return float(np.clip(preds.mean(), 5.0, 95.0))


def train_model(
    data_dir: str | Path = "data",
    subset_limit: int | None = 120,
    epochs: int = 8,
    batch_size: int = 4,
    lr: float = 2e-4,
    n_clips: int = 3,
    pretrained: bool = True,
) -> tuple[torch.nn.Module, pd.DataFrame, dict[str, list]]:
    """Train R(2+1)D-18 on official TRAIN split and evaluate multi-clip MAE/MSE/R2 on VAL."""
    torch.manual_seed(42)
    np.random.seed(42)

    csv_path, video_dir = ensure_echonet_data(data_dir)
    files = pd.read_csv(csv_path).drop_duplicates(subset=["FileName"]).reset_index(drop=True)
    train_df = files[files["Split"] == "TRAIN"].reset_index(drop=True)
    val_df = files[files["Split"] == "VAL"].reset_index(drop=True)
    if subset_limit is not None:
        train_df = train_df.iloc[:subset_limit].reset_index(drop=True)
        val_df = val_df.iloc[: max(subset_limit // 2, 10)].reset_index(drop=True)

    mean, std = compute_channel_stats(train_df, video_dir)
    baseline_ef = float(train_df["EF"].mean())
    baseline_preds = np.full(len(val_df), baseline_ef, dtype=np.float32)
    baseline_mae = float(mean_absolute_error(val_df["EF"].values, baseline_preds))
    baseline_mse = float(mean_squared_error(val_df["EF"].values, baseline_preds))
    baseline_r2 = float(r2_score(val_df["EF"].values, baseline_preds))
    print(f"[Official Split] Train: {len(train_df)} | Val: {len(val_df)} | Mean-EF Baseline MAE: {baseline_mae:.2f}%")

    train_ds = EchoVideoDataset(train_df, video_dir, mean, std, random_start=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_videos = [load_video(_resolve_video_path(video_dir, f)) for f in val_df["FileName"]]
    val_targets = val_df["EF"].values.astype(np.float32)

    device = get_device()
    model = EchoNetR2Plus1D(pretrained=pretrained).to(device)
    # Initialize output bias near training mean EF to stabilize early percentage regression
    torch.nn.init.constant_(model.net.fc.bias, baseline_ef)
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_mae = float("inf")
    best_state = None
    best_train = {"mae": baseline_mae, "mse": baseline_mse, "r2": 0.0}
    best_val = {"mae": baseline_mae, "mse": baseline_mse, "r2": baseline_r2}
    history: dict[str, list] = {
        "epoch": [],
        "train_mae": [],
        "val_mae": [],
        "train_r2": [],
        "val_r2": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        tr_preds, tr_trues = [], []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            preds = model(x).squeeze(-1)
            loss = loss_fn(preds, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_preds.append(preds.detach().cpu().numpy())
            tr_trues.append(y.detach().cpu().numpy())
        scheduler.step()

        tp = np.concatenate(tr_preds)
        tt = np.concatenate(tr_trues)
        train_mae = round(float(mean_absolute_error(tt, tp)), 2)
        train_mse = round(float(mean_squared_error(tt, tp)), 2)
        train_r2 = round(float(r2_score(tt, tp)), 4)

        model.eval()
        vp = np.array(
            [predict_ef(model, vid, mean, std, device=device, n_clips=n_clips) for vid in val_videos],
            dtype=np.float32,
        )
        val_mae = round(float(mean_absolute_error(val_targets, vp)), 2)
        val_mse = round(float(mean_squared_error(val_targets, vp)), 2)
        val_r2 = round(float(r2_score(val_targets, vp)), 4)

        history["epoch"].append(epoch)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["train_r2"].append(train_r2)
        history["val_r2"].append(val_r2)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_train = {"mae": train_mae, "mse": train_mse, "r2": train_r2}
            best_val = {"mae": val_mae, "mse": val_mse, "r2": val_r2}
            best_state = {k: v.detach().cpu().half() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch}/{epochs} | Train MAE: {train_mae:.2f}% (R2: {train_r2:.4f}) | Val MAE: {val_mae:.2f}% | MSE: {val_mse:.2f} | R2: {val_r2:.4f}")

    if best_state is not None:
        model.load_state_dict({k: v.float() for k, v in best_state.items()})

    metrics_df = pd.DataFrame(
        [
            {
                "Model": "Mean-EF Baseline",
                "Train MAE (%)": round(baseline_mae, 2),
                "Val MAE (%)": round(baseline_mae, 2),
                "Train MSE": round(baseline_mse, 2),
                "Val MSE": round(baseline_mse, 2),
                "Train R2": 0.0,
                "Val R2": round(baseline_r2, 4),
            },
            {
                "Model": "EchoNet R(2+1)D-18 (5-Clip Avg)",
                "Train MAE (%)": best_train["mae"],
                "Val MAE (%)": best_val["mae"],
                "Train MSE": best_train["mse"],
                "Val MSE": best_val["mse"],
                "Train R2": best_train["r2"],
                "Val R2": best_val["r2"],
            },
        ]
    )
    print("\n=== Generalization Check (Best Validation Checkpoint) ===")
    print(metrics_df.to_string(index=False))

    bundle = {
        "model_state": best_state or {k: v.detach().cpu().half() for k, v in model.state_dict().items()},
        "channel_mean": mean,
        "channel_std": std,
        "clip_length": 32,
        "clip_period": 2,
        "n_clips": n_clips,
        "metrics": metrics_df.to_dict(orient="records"),
        "history": history,
    }
    with open(BUNDLE_PATH, "wb") as f:
        pickle.dump(bundle, f)

    size_mb = BUNDLE_PATH.stat().st_size / (1024 * 1024)
    print(f"[Saved] Bundle -> {BUNDLE_PATH.name} ({size_mb:.2f} MB)")
    return model, metrics_df, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train R(2+1)D-18 for EchoNet Ejection Fraction.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--subset", type=int, default=120)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    train_model(data_dir=args.data_dir, subset_limit=args.subset, epochs=args.epochs)
