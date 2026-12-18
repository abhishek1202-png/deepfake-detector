import tempfile
import cv2
import numpy as np
from PIL import Image
import torch
import streamlit as st
from transformers import pipeline

MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"
DEVICE = 0 if torch.cuda.is_available() else -1  # 0 = GPU, -1 = CPU

FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


@st.cache_resource
def load_detector():
    return pipeline("image-classification", model=MODEL_ID, device=DEVICE)


def crop_largest_face(rgb_img: np.ndarray, margin: float = 0.25) -> Image.Image:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    faces = FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return Image.fromarray(rgb_img)

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    pad_x, pad_y = int(w * margin), int(h * margin)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(rgb_img.shape[1], x + w + pad_x), min(rgb_img.shape[0], y + h + pad_y)
    return Image.fromarray(rgb_img[y1:y2, x1:x2])


def predict_fake_score(detector, pil_img: Image.Image) -> float:
    """Returns probability (0.0 to 1.0) that the image is Deepfake."""
    results = detector(pil_img)
    scores = {r["label"].lower(): float(r["score"]) for r in results}
    for key, val in scores.items():
        if "fake" in key or "deepfake" in key:
            return val
    return 1.0 - max(scores.values()) if scores else 0.5


def analyze_video(detector, video_path: str, max_frames: int = 16):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total_frames // max_frames) if total_frames > 0 else 1

    frame_probs = []
    idx = 0
    while cap.isOpened() and len(frame_probs) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_img = crop_largest_face(rgb)
            frame_probs.append(predict_fake_score(detector, face_img))
        idx += 1

    cap.release()
    return frame_probs


def show_verdict(prob_fake: float):
    is_fake = prob_fake >= 0.5
    label = "DEEPFAKE (FAKE)" if is_fake else "REAL"
    confidence = prob_fake if is_fake else (1.0 - prob_fake)

    if is_fake:
        st.error(f"Prediction: **{label}** — {confidence * 100:.1f}% confidence")
    else:
        st.success(f"Prediction: **{label}** — {confidence * 100:.1f}% confidence")


# ---------------- Streamlit UI ----------------
st.set_page_config(page_title="Deepfake Detector", layout="centered")
st.title("Deepfake Detection App")
st.caption(f"Powered by pretrained ViT (`{MODEL_ID}`) • Running on {'GPU' if DEVICE == 0 else 'CPU'}")

with st.spinner("Loading pretrained deepfake model (first run downloads weights)..."):
    detector = load_detector()

mode = st.radio("Choose input type:", ["Image", "Video"], horizontal=True)

if mode == "Image":
    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        rgb = np.array(image)
        face_crop = crop_largest_face(rgb)

        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
        with col2:
            st.image(face_crop, caption="Detected Face Crop", use_container_width=True)

        if st.button("Analyze Image", type="primary"):
            with st.spinner("Analyzing..."):
                prob_fake = predict_fake_score(detector, face_crop)
            show_verdict(prob_fake)
            st.progress(prob_fake, text=f"Fake probability: {prob_fake * 100:.1f}%")

else:
    uploaded = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"])
    if uploaded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        st.video(tmp_path)
        if st.button("Analyze Video", type="primary"):
            with st.spinner("Extracting frames and checking faces..."):
                probs = analyze_video(detector, tmp_path, max_frames=16)
            if not probs:
                st.warning("Could not read frames from this video.")
            else:
                avg_prob = float(np.mean(probs))
                show_verdict(avg_prob)
                st.caption(f"Analyzed {len(probs)} sampled frames")
                st.line_chart({"Fake Probability per Frame": probs})
