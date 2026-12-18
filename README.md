---
title: Deepfake Detector
emoji: 🔍
colorFrom: blue
colorTo: red
sdk: docker
app_port: 8501
---

# Deepfake Detection App

A runnable Streamlit web application that classifies **images** and **videos** as **Real** or **Deepfake (Fake)** using the pretrained Vision Transformer model `prithivMLmods/Deep-Fake-Detector-v2-Model` from Hugging Face and OpenCV face detection.

## Features
- **Image Detection:** Detects and crops the largest face with a 25% margin, then outputs the Real/Fake prediction and confidence score.
- **Video Detection:** Samples frames across the uploaded video, detects faces per frame, averages the fake probabilities, and plots frame-by-frame scores.
- **Zero Training Required:** Automatically downloads pretrained weights from Hugging Face on first run.

## Run Locally
```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy for Free
- **Streamlit Community Cloud:** Push this folder to a public GitHub repo, sign in at [share.streamlit.io](https://share.streamlit.io), select `app.py`, and deploy.
- **Hugging Face Spaces (Docker SDK):** Create a new Docker Space and upload `app.py`, `requirements.txt`, `Dockerfile`, and `README.md`.
