# app.py  -- final corrected version for your repo layout
import os
import tempfile
import cv2
import numpy as np
import torch
import streamlit as st
from scipy.signal import find_peaks, butter, filtfilt

# import DeepPhys from deepphys/DeepPhys_model.py (matches your tree)
from deepphys.DeepPhys_model import DeepPhys

st.set_page_config(page_title="DeepPhys HR (Repo)", layout="wide")

# --------------------------
# Utilities tuned to your layout
# --------------------------
def find_checkpoint_in_folder(folder="checkpoint"):
    """Return first .pth/.pt file in checkpoint folder, or None."""
    if not os.path.isdir(folder):
        return None
    for fname in os.listdir(folder):
        if fname.endswith(".pth") or fname.endswith(".pt"):
            return os.path.join(folder, fname)
    return None

@st.cache_resource
def load_model(checkpoint_path: str, img_size: int = 72, device_str: str = "cpu"):
    """Load DeepPhys, strip 'module.' prefixes and move to device."""
    device = torch.device(device_str)
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        state_dict = ckpt['state_dict']
    else:
        state_dict = ckpt
    new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model = DeepPhys(img_size=img_size)
    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, device

def preprocess_frame(face_img, prev_face=None, img_size=72):
    face = cv2.resize(face_img, (img_size, img_size))
    face = face.astype(np.float32) / 255.0
    face = np.transpose(face, (2, 0, 1))  # (3,H,W)
    if prev_face is None:
        motion = np.zeros_like(face)
    else:
        prev = cv2.resize(prev_face, (img_size, img_size))
        prev = prev.astype(np.float32) / 255.0
        prev = np.transpose(prev, (2, 0, 1))
        motion = face - prev
    full = np.concatenate((motion, face), axis=0)  # (6,H,W)
    tensor = torch.from_numpy(full).unsqueeze(0)  # (1,6,H,W)
    return tensor

def bandpass_filter(signal, fs, low=0.7, high=4.0, order=3):
    nyq = 0.5 * fs
    lowcut = low / nyq
    highcut = high / nyq
    b, a = butter(order, [lowcut, highcut], btype='band')
    try:
        filtered = filtfilt(b, a, signal)
    except Exception:
        filtered = signal
    return filtered

def moving_average(x, w=5):
    if len(x) < 1:
        return x
    return np.convolve(x, np.ones(w)/w, mode='same')

def estimate_bpm(signal_buffer, fps, min_peaks=2, peak_distance_sec=0.5):
    if len(signal_buffer) < 30:
        return None
    sig = np.array(signal_buffer, dtype=np.float32)
    if np.std(sig) < 1e-6:
        return None
    sig = (sig - np.mean(sig)) / (np.std(sig) + 1e-8)
    distance = int(max(1, round(peak_distance_sec * fps)))
    peaks, _ = find_peaks(sig, distance=distance)
    if len(peaks) >= min_peaks:
        intervals = np.diff(peaks) / float(fps)
        avg_interval = np.mean(intervals)
        if avg_interval <= 0:
            return None
        bpm = 60.0 / avg_interval
        return float(bpm)
    return None

# --------------------------
# UI (uses repo-specific defaults)
# --------------------------
st.title("DeepPhys — Real-time HR (adjusted)")

col1, col2 = st.columns([3, 1])
with col2:
    st.header("Settings")
    auto_ckpt = find_checkpoint_in_folder("checkpoint")
    default_ckpt = auto_ckpt if auto_ckpt is not None else ""
    checkpoint_path = st.text_input("Checkpoint path (relative)", value=default_ckpt)
    img_size = st.selectbox("Image size", [36, 72, 96], index=1)
    buffer_size = st.slider("Signal buffer (frames)", min_value=60, max_value=1000, value=300, step=10)
    smoothing = st.slider("Smoothing window (frames)", min_value=1, max_value=31, value=5, step=2)
    do_bandpass = st.checkbox("Apply bandpass (0.7–4.0 Hz)", value=True)
    low_hz = st.number_input("Low Hz", value=0.7, step=0.1)
    high_hz = st.number_input("High Hz", value=4.0, step=0.1)
    run_button = st.button("Start", key="start_button")

with col1:
    source = st.radio("Input source", ["Webcam", "Upload Video"])
    frame_display = st.image(np.zeros((480, 640, 3), dtype=np.uint8))
    status = st.empty()

# choose cascade: local override preferred
local_cascade = "haarcascade_frontalface_default.xml"
if os.path.exists(local_cascade):
    cascade_path = local_cascade
else:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# checkpoint checks
if checkpoint_path == "":
    st.warning("No checkpoint selected. Place a .pth in `checkpoint/` or enter path above.")
    st.stop()
if not os.path.exists(checkpoint_path):
    st.error(f"Checkpoint not found: {checkpoint_path}")
    st.stop()

# load model
device_str = "cuda" if torch.cuda.is_available() else "cpu"
model, device = load_model(checkpoint_path, img_size=img_size, device_str=device_str)

# Capture setup
cap = None
temp_video_path = None
if source == "Upload Video":
    uploaded = st.file_uploader("Upload video (.mp4/.avi)", type=["mp4", "avi"])
    if uploaded is not None:
        tempf = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tempf.write(uploaded.read())
        tempf.flush()
        temp_video_path = tempf.name
        cap = cv2.VideoCapture(temp_video_path)
    else:
        cap = None
elif source == "Webcam":
    cap = cv2.VideoCapture(0)

if not run_button:
    st.info("Press Start after configuring settings.")
    st.stop()

if cap is None or not cap.isOpened():
    st.error("Unable to open video source.")
    if temp_video_path and os.path.exists(temp_video_path):
        try:
            os.remove(temp_video_path)
        except Exception:
            pass
    st.stop()

fps = cap.get(cv2.CAP_PROP_FPS)
if fps is None or fps <= 1:
    fps = 30.0
fps = float(fps)

prev_face = None
ppg_signal = []

# ---- STOP button (single widget, stored in session_state) ----
if "stop" not in st.session_state:
    st.session_state.stop = False

# Create the Stop button once. If clicked, set session_state.stop True.
if st.button("Stop", key="stop_button"):
    st.session_state.stop = True

# Main processing loop — single loop, checks session_state.stop to break cleanly.
try:
    while cap.isOpened() and not st.session_state.stop:
        ret, frame = cap.read()
        if not ret:
            break

        display_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

        if len(faces) > 0:
            x, y, w, h = faces[0]
            pad = int(0.15 * h)
            y0 = max(0, y - pad); y1 = min(frame.shape[0], y + h + pad)
            x0 = max(0, x - pad); x1 = min(frame.shape[1], x + w + pad)
            face_roi = frame[y0:y1, x0:x1]
            cv2.rectangle(display_frame, (x0, y0), (x1, y1), (0, 255, 0), 2)

            inp = preprocess_frame(face_roi, prev_face, img_size=img_size)
            prev_face = face_roi.copy()

            inp = inp.to(device)
            with torch.no_grad():
                out = model(inp)             # expected shape (1,1) or (1,)
                val = out.view(-1).cpu().numpy().astype(float)[0]
            ppg_signal.append(val)
            if len(ppg_signal) > buffer_size:
                ppg_signal = ppg_signal[-buffer_size:]

            proc_sig = np.array(ppg_signal, dtype=np.float32)
            if do_bandpass and len(proc_sig) > 10:
                proc_sig = bandpass_filter(proc_sig, fs=fps, low=low_hz, high=high_hz)
            if smoothing > 1:
                proc_sig = moving_average(proc_sig, smoothing)

            bpm = estimate_bpm(proc_sig, fps)
            if bpm is not None:
                cv2.putText(display_frame, f"HR: {bpm:.1f} BPM", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                status.text(f"Heart Rate: {bpm:.1f} BPM  |  Frames: {len(ppg_signal)}  |  FPS: {fps:.1f}")
            else:
                status.text(f"Collecting signal... Frames: {len(ppg_signal)}  FPS: {fps:.1f}")
        else:
            status.text("No face detected. Please position your face in view.")

        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        frame_display.image(display_frame, channels="RGB")

except Exception as e:
    st.error(f"Error during processing: {e}")

finally:
    try:
        cap.release()
    except Exception:
        pass
    if temp_video_path and os.path.exists(temp_video_path):
        try:
            os.remove(temp_video_path)
        except Exception:
            pass

    # reset stop state so next run starts fresh
    st.session_state.stop = False
