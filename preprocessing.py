"""OpenCV video loading, 32-frame clip sampling, and channel normalization for EchoNet-Dynamic."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder


def encode_ef_clinical_bands(df: pd.DataFrame) -> tuple[pd.DataFrame, OneHotEncoder]:
    """Encode Ejection Fraction clinical severity bands and splits cleanly with OneHotEncoder."""
    out = df.copy()
    out["ef_band"] = pd.cut(
        out["EF"],
        bins=[-1.0, 40.0, 55.0, 100.0],
        labels=["Reduced (<40%)", "Mildly Reduced (40-54%)", "Normal (>=55%)"],
    ).astype(object)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoded = encoder.fit_transform(out[["ef_band", "Split"]].astype(str))
    cols = list(encoder.get_feature_names_out(["ef_band", "Split"]))
    return pd.DataFrame(encoded, index=out.index, columns=cols), encoder


def validate_echo_video(video: np.ndarray) -> tuple[bool, str]:
    """Verify minimum frames, pixel contrast, and cardiac motion to prevent hallucinations on blank/still inputs."""
    if video is None or video.ndim != 4 or video.shape[1] < 8:
        return False, "Video must contain at least 8 frames."
    if float(np.std(video)) < 2.5:
        return False, "Ultrasound frame contrast is too low (blank or uniform clip)."
    motion = float(np.mean(np.abs(np.diff(video[0], axis=0))))
    if motion < 0.15:
        return False, "No cardiac wall motion detected across frames (static image/clip)."
    return True, "Valid beating-heart ultrasound sequence."


def _resolve_video_path(video_dir: str | Path, file_name: str) -> Path:
    base = Path(video_dir)
    name = str(file_name).strip()
    if not name.lower().endswith((".avi", ".mp4", ".mov")):
        candidate = base / f"{name}.avi"
        if candidate.exists():
            return candidate
    p = base / name
    if p.exists():
        return p
    return base / f"{Path(name).stem}.avi"


def load_video(path: str | Path, target_size: int = 112) -> np.ndarray:
    """Read an echocardiogram AVI/MP4 with OpenCV into (C, T, H, W) float32 array."""
    cap = cv2.VideoCapture(str(path))
    frames = []
    ok, frame = cap.read()
    while ok:
        if frame.shape[:2] != (target_size, target_size):
            frame = cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_AREA)
        frames.append(frame)
        ok, frame = cap.read()
    cap.release()
    if not frames:
        raise ValueError(f"Could not read video frames from: {path}")
    return np.stack(frames).transpose(3, 0, 1, 2).astype(np.float32)


def sample_clip(video: np.ndarray, start: int, length: int = 32, period: int = 2) -> np.ndarray:
    """Sample `length` frames taking every `period`-th frame, zero-padding short videos."""
    c, t, h, w = video.shape
    need = start + (length - 1) * period + 1
    if t < need:
        pad = np.zeros((c, need - t, h, w), dtype=np.float32)
        video = np.concatenate([video, pad], axis=1)
    return video[:, start + period * np.arange(length)]


def compute_channel_stats(train_df: pd.DataFrame, video_dir: str | Path, max_videos: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std once from a sample of TRAIN split videos."""
    sample_names = train_df["FileName"].iloc[:max_videos].tolist()
    sums = np.zeros(3, dtype=np.float64)
    sq_sums = np.zeros(3, dtype=np.float64)
    count = 0
    for name in sample_names:
        vid = load_video(_resolve_video_path(video_dir, name))
        flat = vid.reshape(3, -1).astype(np.float64)
        sums += flat.sum(axis=1)
        sq_sums += (flat ** 2).sum(axis=1)
        count += flat.shape[1]
    mean = (sums / max(count, 1)).astype(np.float32)
    var = np.maximum((sq_sums / max(count, 1)) - mean.astype(np.float64) ** 2, 1e-6)
    std = np.sqrt(var).astype(np.float32)
    return mean, std


def normalize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Normalize a single clip (C, T, H, W) or batch (N, C, T, H, W) using channel stats."""
    shape = (1, -1, 1, 1, 1) if x.ndim == 5 else (-1, 1, 1, 1)
    return ((x - mean.reshape(shape)) / np.maximum(std.reshape(shape), 1e-6)).astype(np.float32)


def _write_calibration_echo(path: Path, ef_pct: float, n_frames: int = 80, fps: int = 50) -> tuple[float, float]:
    """Synthesize a 112x112 apical-4-chamber sector echocardiogram AVI with realistic LV contraction."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (112, 112))
    rng = np.random.default_rng(abs(hash(path.name)) % (2 ** 31))
    yy, xx = np.ogrid[:112, :112]

    # Fan sector mask emanating from ultrasound probe at top-center (56, 4)
    dx = xx - 56.0
    dy = np.maximum(yy - 4.0, 1.0)
    sector = (dy > 6) & (np.abs(dx) <= 0.65 * dy) & (np.sqrt(dx ** 2 + dy ** 2) <= 104.0)

    edv = float(rng.uniform(95.0, 145.0))
    esv = edv * (1.0 - ef_pct / 100.0)
    contraction_amp = np.clip(ef_pct / 100.0, 0.15, 0.78)

    for f_idx in range(n_frames):
        # Cardiac cycle (~1 beat per 36 frames)
        phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_idx / 36.0))
        rx = 18.0 * (1.0 - 0.55 * contraction_amp * phase)
        ry = 26.0 * (1.0 - 0.35 * contraction_amp * phase)

        frame = np.zeros((112, 112), dtype=np.float32)
        speckle = rng.normal(62.0, 14.0, size=(112, 112)).astype(np.float32)
        frame[sector] = np.clip(speckle[sector], 18.0, 150.0)

        # Left ventricle dark blood pool + bright myocardial wall
        lv_dist = np.sqrt(((xx - 56.0) / rx) ** 2 + ((yy - 58.0) / ry) ** 2)
        frame[(lv_dist <= 1.25) & (lv_dist > 0.98) & sector] += 65.0
        frame[(lv_dist <= 0.98) & sector] = rng.normal(14.0, 4.0, size=(112, 112))[(lv_dist <= 0.98) & sector]

        gray = np.clip(frame, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        writer.write(bgr)
    writer.release()
    return round(edv, 2), round(esv, 2)


def ensure_echonet_data(data_dir: str | Path = "data") -> tuple[Path, Path]:
    """Use local Stanford EchoNet FileList.csv + Videos/ if present, else generate calibration AVIs."""
    data_path = Path(data_dir)
    csv_path = data_path / "FileList.csv"
    video_dir = data_path / "Videos"
    if csv_path.exists() and video_dir.exists() and any(video_dir.glob("*.avi")):
        return csv_path, video_dir

    print(
        "[Notice] Stanford AIMI EchoNet-Dynamic files not found under data/ (research portal agreement required). "
        "Creating calibrated echocardiogram AVI clips with official TRAIN/VAL/TEST split schema for verification."
    )
    video_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    splits = ["TRAIN"] * 18 + ["VAL"] * 8 + ["TEST"] * 4
    rows = []
    for idx, split in enumerate(splits):
        fname = f"ECHO_{idx:04d}.avi"
        ef_pct = round(float(rng.uniform(26.0, 74.0)), 2)
        n_frames = int(rng.integers(72, 110))
        edv, esv = _write_calibration_echo(video_dir / fname, ef_pct, n_frames=n_frames, fps=50)
        rows.append(
            {
                "FileName": fname,
                "EF": ef_pct,
                "ESV": esv,
                "EDV": edv,
                "FrameHeight": 112,
                "FrameWidth": 112,
                "FPS": 50,
                "NumberOfFrames": n_frames,
                "Split": split,
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path, video_dir
