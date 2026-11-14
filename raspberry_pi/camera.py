"""Captura de video via libcamera (IMX219) no Raspberry Pi.

Entrega frames BGR coloridos (no escuro com IR o preview fica rosado).
O monitor converte para escala de cinza antes do HOG/landmarks, igual ao PC.

A captura roda em thread propria: o laco principal nunca fica parado
esperando a camera, e a conversao de cor/resize acontece em paralelo com
a deteccao. Isso nao muda nenhum resultado, so tira espera do caminho
critico.
"""

from __future__ import annotations

from typing import Optional, Tuple
import threading

import cv2
import numpy as np


class LibcameraStream:
    """Wrapper compativel com VideoStream do imutils (start/read/stop)."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        webcam_fallback: int = 0,
        flip_horizontal: bool = False,
        rotate_degrees: int = 0,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.webcam_fallback = webcam_fallback
        self.flip_horizontal = flip_horizontal
        self.rotate_degrees = rotate_degrees
        self._cap: Optional[cv2.VideoCapture] = None
        self._backend = ""
        self._logged_first_frame = False
        self._logged_resize_warning = False
        self.last_raw_shape: Tuple[int, int] = (0, 0)
        # Thread de captura: guarda sempre o frame mais recente. Frames que
        # chegam enquanto o monitor processa sobrescrevem o anterior, entao
        # nunca forma fila nem atraso acumulado.
        self._cond = threading.Condition()
        self._latest: Optional[np.ndarray] = None
        self._stopped = False
        self._thread: Optional[threading.Thread] = None

    def _gstreamer_pipeline(self) -> str:
        # AE ligado + AWB auto para cenas escuras com IR (preview pode ficar rosado).
        return (
            "libcamerasrc awb-mode=auto ae-enable=true ! "
            f"video/x-raw,width={self.width},height={self.height},"
            f"framerate={self.fps}/1 ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink drop=true max-buffers=1 sync=false"
        )

    def _open_gstreamer(self) -> bool:
        pipeline = self._gstreamer_pipeline()
        cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        if cap is not None and cap.isOpened():
            self._cap = cap
            self._backend = "gstreamer"
            return True
        if cap is not None:
            cap.release()
        return False

    def _open_v4l2(self) -> bool:
        cap = cv2.VideoCapture(self.webcam_fallback, cv2.CAP_V4L2)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self._cap = cap
        self._backend = "v4l2"
        return True

    def _apply_orientation(self, frame: np.ndarray) -> np.ndarray:
        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)
        if self.rotate_degrees == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.rotate_degrees == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.rotate_degrees == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def start(self) -> "LibcameraStream":
        if self._open_gstreamer():
            print(
                f"[CAMERA] libcamera via GStreamer "
                f"({self.width}x{self.height}@{self.fps})"
            )
        elif self._open_v4l2():
            print(f"[CAMERA] fallback V4L2 /dev/video{self.webcam_fallback}")
        else:
            raise RuntimeError(
                "Falha ao abrir camera CSI. Verifique libcamera e cabo flat."
            )
        self._stopped = False
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        """Le da camera sem parar e publica sempre o frame mais novo."""
        while not self._stopped:
            if self._cap is None:
                break
            ok, frame = self._cap.read()
            if not ok or frame is None:
                continue
            frame = self._normalize(frame)
            with self._cond:
                self._latest = frame
                self._cond.notify()

    def read(self, timeout: float = 2.0) -> Optional[np.ndarray]:
        """Devolve o proximo frame capturado (espera se ainda nao chegou)."""
        with self._cond:
            if self._latest is None:
                self._cond.wait(timeout)
            frame = self._latest
            self._latest = None
        return frame

    def _normalize(self, frame: np.ndarray) -> Optional[np.ndarray]:
        raw_h, raw_w = frame.shape[:2]
        self.last_raw_shape = (raw_h, raw_w)

        if raw_w != self.width or raw_h != self.height:
            if not self._logged_resize_warning:
                print(
                    f"[CAMERA] Normalizando captura {raw_w}x{raw_h} "
                    f"-> {self.width}x{self.height}"
                )
                self._logged_resize_warning = True
            frame = cv2.resize(
                frame,
                (self.width, self.height),
                interpolation=cv2.INTER_AREA,
            )

        frame = self._apply_orientation(frame)

        if not self._logged_first_frame:
            out_h, out_w = frame.shape[:2]
            print(
                f"[CAMERA] Primeiro frame: pedido {self.width}x{self.height}, "
                f"recebido {raw_w}x{raw_h}, entregue {out_w}x{out_h}"
            )
            self._logged_first_frame = True

        return np.ascontiguousarray(frame)

    def stop(self) -> None:
        self._stopped = True
        with self._cond:
            self._latest = None
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
