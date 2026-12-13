"""Streamlit UI for Heart Pumping Strength (Ejection Fraction %) from Ultrasound Video."""

from pathlib import Path
import pickle
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch

from preprocessing import load_video, validate_echo_video
from train_model import BUNDLE_PATH, EchoNetR2Plus1D, predict_ef

st.set_page_config(
    page_title="Heart Pumping Strength (EchoNet EF)",
    layout="wide",
)


@st.cache_resource
def load_echonet_model():
    """Load R(2+1)D-18 checkpoint and channel stats from echonet_ef_bundle.pkl."""
    bundle_path = Path(BUNDLE_PATH)
    mean = np.array([32.0, 32.0, 32.0], dtype=np.float32)
    std = np.array([30.0, 30.0, 30.0], dtype=np.float32)
    n_clips = 5

    if bundle_path.exists():
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
        model = EchoNetR2Plus1D(pretrained=False)
        state_fp32 = {k: v.float() for k, v in bundle["model_state"].items()}
        model.load_state_dict(state_fp32)
        mean = np.asarray(bundle.get("channel_mean", mean), dtype=np.float32)
        std = np.asarray(bundle.get("channel_std", std), dtype=np.float32)
        n_clips = int(bundle.get("n_clips", n_clips))
    else:
        model = EchoNetR2Plus1D(pretrained=True)

    model.eval()
    return model, mean, std, n_clips


def _make_demo_echo_video(n_frames: int = 72) -> np.ndarray:
    """Create a synthetic beating-heart echocardiogram tensor (3, T, 112, 112) when no video is uploaded."""
    yy, xx = np.ogrid[:112, :112]
    dx = xx - 56.0
    dy = np.maximum(yy - 4.0, 1.0)
    sector = (dy > 6) & (np.abs(dx) <= 0.65 * dy) & (np.sqrt(dx ** 2 + dy ** 2) <= 104.0)
    rng = np.random.default_rng(7)
    frames = []
    for f_idx in range(n_frames):
        phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * f_idx / 36.0))
        rx = 18.0 * (1.0 - 0.34 * phase)
        ry = 26.0 * (1.0 - 0.22 * phase)
        frame = np.zeros((112, 112), dtype=np.float32)
        frame[sector] = 62.0 + rng.normal(0.0, 10.0, size=(112, 112))[sector]
        lv = np.sqrt(((xx - 56.0) / rx) ** 2 + ((yy - 58.0) / ry) ** 2)
        frame[(lv <= 1.25) & (lv > 0.98) & sector] += 60.0
        frame[(lv <= 0.98) & sector] = 14.0
        gray = np.clip(frame, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return np.stack(frames).transpose(3, 0, 1, 2).astype(np.float32)


def _decode_uploaded_video(uploaded_file) -> np.ndarray:
    suffix = Path(uploaded_file.name).suffix or ".avi"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(uploaded_file.read())
        tmp.flush()
        return load_video(tmp.name, target_size=112)


model, ch_mean, ch_std, default_n_clips = load_echonet_model()

with st.sidebar:
    st.title("Heart Pumping Strength")
    st.write(
        "Estimates left-ventricular ejection fraction percentage from apical-4-chamber "
        "ultrasound video using multi-clip spatiotemporal averaging."
    )

st.title("Heart Pumping Strength From Ultrasound Video")
st.write(
    "Upload a resting echocardiogram video (.avi or .mp4) and select how many temporal clips "
    "to average across the cardiac cycle."
)

with st.container(border=True):
    col_vid, col_in = st.columns([1.1, 1])

    with col_in:
        n_clips = st.slider("Clips Averaged Across Video", min_value=1, max_value=10, value=default_n_clips)
        uploaded = st.file_uploader("Upload Echocardiogram Video (.avi, .mp4)", type=["avi", "mp4", "mov"])

    if uploaded is not None:
        video_arr = _decode_uploaded_video(uploaded)
    else:
        video_arr = _make_demo_echo_video()

    t_total = video_arr.shape[1]
    idx_early = 0
    idx_mid = t_total // 2
    with col_vid:
        st.subheader("Cardiac Cycle Preview Frames")
        f1, f2 = st.columns(2)
        f1.image(video_arr[0, idx_early].astype(np.uint8), caption=f"Frame {idx_early + 1} (Diastole phase)", clamp=True)
        f2.image(video_arr[0, idx_mid].astype(np.uint8), caption=f"Frame {idx_mid + 1} (Systole phase)", clamp=True)
        st.caption(f"Video frames loaded: {t_total} | Resolution: 112x112")

    with col_in:
        valid_vid, vid_reason = validate_echo_video(video_arr)
        if not valid_vid:
            st.warning(f"Input blocked from inference: {vid_reason}")
        elif st.button("Predict Ejection Fraction", type="primary"):
            ef_pred, ef_std = predict_ef(
                model,
                video_arr,
                ch_mean,
                ch_std,
                device=torch.device("cpu"),
                n_clips=n_clips,
                return_uncertainty=True,
            )
            st.session_state["echo_ef"] = ef_pred
            st.session_state["echo_std"] = ef_std
            st.session_state["echo_clips"] = n_clips

        if "echo_ef" in st.session_state:
            ef = st.session_state["echo_ef"]
            ef_std = st.session_state.get("echo_std", 0.0)
            used_clips = st.session_state["echo_clips"]
            m1, m2 = st.columns(2)
            m1.metric("Ejection Fraction", f"{ef:.1f}%")
            m2.metric("Clips Averaged", f"{used_clips}")
            st.write(f"Clip-to-clip consistency (± std): **± {ef_std:.1f}%**")

            if ef_std >= 8.0:
                st.warning("High clip variance detected — review video window and image quality.")
            elif ef >= 55.0:
                st.info("Normal left-ventricular pumping range (typically 55% to 70%).")
            elif ef >= 40.0:
                st.warning("Mildly reduced ejection fraction range (40% to 54%).")
            else:
                st.error("Reduced ejection fraction range (below 40%).")
