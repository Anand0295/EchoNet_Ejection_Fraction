# Heart Pumping Strength From Ultrasound Video

## About Dataset

The **EchoNet-Dynamic** dataset from Stanford University contains **10,030 apical-4-chamber echocardiogram videos**, each collected from a unique patient during routine clinical imaging and standardized to `112x112` AVI format. Every video is paired with cardiologist-verified left-ventricular measurements including **ejection fraction (EF)** as a percentage, end-systolic volume (ESV), end-diastolic volume (EDV), and official `TRAIN`, `VAL`, and `TEST` split assignments.

Evaluating pumping strength requires temporal motion rather than a single still frame. Using OpenCV to read spatiotemporal clips of 32 frames sampled every second frame (`period=2`), normalizing with training channel statistics, training a Kinetics-400 pretrained `R(2+1)D-18` video CNN, and averaging predictions across multiple clips captures the full contraction cycle.

## Dataset Features

- **FileName:** Echocardiogram AVI identifier.
- **EF:** Target left-ventricular ejection fraction expressed as a percentage (`0-100%`).
- **ESV / EDV:** Left-ventricular volumes at end-systole and end-diastole.
- **FPS / NumberOfFrames:** Acquisition frame rate and video length.
- **Split:** Official patient-disjoint dataset assignment (`TRAIN`, `VAL`, `TEST`).

## Potential Applications

- Automated Left-Ventricular Ejection Fraction Estimation
- Spatiotemporal Medical Video Regression with 3D CNNs
- Multi-Clip Cardiac Cycle Inference Averaging
- Patient-Level Ultrasound Quality Assessment
- Interactive Cardiology Decision Support with Streamlit

## Learning Objectives

- Respect official patient-level `TRAIN`, `VAL`, and `TEST` assignments in `FileList.csv`.
- Decode variable-length AVI videos into `(channels, frames, height, width)` arrays using OpenCV.
- Sample 32-frame clips (`period=2`) with random start augmentation during training and padding for short videos.
- Normalize channels strictly using mean and standard deviation computed on `TRAIN` videos.
- Fine-tune `r2plus1d_18` (`KINETICS400_V1`) on raw EF percentage targets and evaluate multi-clip averaged MAE, MSE, and $R^2$ against a constant mean-EF baseline.

## Dataset Characteristics

- Videos: **10,030** echocardiography AVI clips (`112x112`)
- Task Type: Spatiotemporal Video Regression (EF Percentage)
- Model: Pretrained `R(2+1)D-18` (`r2plus1d_18`)
- Metrics: Mean Absolute Error (% EF), MSE, and $R^2$
- Domain: Cardiovascular Ultrasound Imaging

This repository implements the complete echocardiogram preprocessing, clip sampling, multi-clip averaging, and clean Streamlit inference workflow without tracking licensed ultrasound videos on GitHub.

## Live App

- https://echonetejectionfraction-gihzpyubzwgsc5qenyp9xb.streamlit.app
