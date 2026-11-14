#!/usr/bin/env bash
# Instala dependencias no Raspberry Pi 4 + IMX219 e valida camera/metricas.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "[INSTALL] Atualizando pacotes do sistema..."
sudo apt-get update
sudo apt-get install -y \
    python3-venv \
    python3-opencv \
    python3-pip \
    cmake \
    build-essential \
    libopenblas-dev \
    liblapack-dev \
    libjpeg-dev \
    espeak \
    ffmpeg \
    gstreamer1.0-tools \
    libgstreamer1.0-dev \
    libcamera-apps

if command -v espeak >/dev/null 2>&1; then
    echo "[INSTALL] espeak OK"
else
    echo "[INSTALL] AVISO: espeak nao encontrado. Rode: sudo apt install espeak"
fi

if command -v ffmpeg >/dev/null 2>&1; then
    echo "[INSTALL] ffmpeg OK"
else
    echo "[INSTALL] AVISO: ffmpeg nao encontrado. Rode: sudo apt install ffmpeg"
fi

echo "[INSTALL] Criando venv..."
# opencv vem do apt (python3-opencv). Sem este flag o venv nao enxerga o cv2.
python3 -m venv --system-site-packages venv
# shellcheck disable=SC1091
source venv/bin/activate

echo "[INSTALL] Instalando dependencias Python (sem opencv pip)..."
pip install --upgrade pip
pip install -r requirements.txt

echo "[INSTALL] Smoke test (camera + rosto + EAR/MAR)..."
python3 - <<'PY'
import math
import sys
import time

import cv2
from imutils import face_utils

from camera import LibcameraStream
from config import MonitorConfig
from detectors import FaceLandmarkDetector
from metrics import eye_aspect_ratio, mouth_aspect_ratio

config = MonitorConfig()
FaceLandmarkDetector.validate_assets(config)
detector = FaceLandmarkDetector(config)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def resize_frame(frame, target_w: int):
    height, width = frame.shape[:2]
    if width == target_w:
        return frame
    target_h = max(1, int(height * (target_w / float(width))))
    return cv2.resize(
        frame,
        (target_w, target_h),
        interpolation=cv2.INTER_AREA,
    )


def detect_with_fallback(gray):
    gray_proc = gray
    rects = detector.detect_faces(gray_proc)
    if not rects:
        gray_clahe = clahe.apply(gray)
        rects = detector.detect_faces(gray_clahe)
        if rects:
            gray_proc = gray_clahe
    if not rects and config.use_haar_detector:
        rects = detector.detect_faces_hog(gray_proc)
        if not rects:
            gray_clahe = clahe.apply(gray)
            rects = detector.detect_faces_hog(gray_clahe)
            if rects:
                gray_proc = gray_clahe
    return rects, gray_proc


stream = LibcameraStream(
    width=config.camera_capture_width,
    height=config.camera_capture_height,
    fps=config.camera_capture_fps,
).start()
time.sleep(1.0)

detected = False
last_ear = None
last_mar = None

try:
    for _ in range(30):
        frame = stream.read()
        if frame is None:
            continue
        frame = resize_frame(frame, config.frame_width)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects, gray_proc = detect_with_fallback(gray)
        if not rects:
            continue
        shape = detector.predictor(gray_proc, rects[0])
        shape = face_utils.shape_to_np(shape)
        left_start, left_end = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        right_start, right_end = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        left_ear = eye_aspect_ratio(shape[left_start:left_end])
        right_ear = eye_aspect_ratio(shape[right_start:right_end])
        ear = (left_ear + right_ear) / 2.0
        mar = mouth_aspect_ratio(shape)
        if math.isfinite(ear) and math.isfinite(mar):
            detected = True
            last_ear = ear
            last_mar = mar
            break
finally:
    stream.stop()

if not detected:
    print(
        "[SMOKE] FALHA: nao foi possivel detectar rosto com EAR/MAR finitos.",
        file=sys.stderr,
    )
    print(
        "[SMOKE] Dica: teste no escuro com IR ligado, rosto visivel na camera.",
        file=sys.stderr,
    )
    print(
        f"[SMOKE] Config: modo simples, Haar={config.use_haar_detector}, "
        f"largura={config.frame_width}px",
        file=sys.stderr,
    )
    sys.exit(1)

print(f"[SMOKE] EAR={last_ear:.3f} MAR={last_mar:.3f}")
print("OK — camera e metricas prontas (modo escuro/IR)")
PY

echo "[INSTALL] Concluido. Ative o venv e rode: python main.py"
echo "[INSTALL] Dica: source venv/bin/activate  (ou .venv/bin/activate)"
