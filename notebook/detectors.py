"""Camada de deteccao de rosto e landmarks.

Responsabilidades deste modulo:
1) validar arquivos externos necessarios;
2) detectar rostos com HOG (dlib) ou Haar (OpenCV);
3) disponibilizar o predictor de 68 landmarks.
"""

from typing import List
import os
import dlib
import cv2

from config import MonitorConfig


class FaceLandmarkDetector:
    """Encapsula detector facial + predictor de landmarks.

    O detector HOG (dlib) tende a ser mais estavel em qualidade.
    O Haar pode ser mais rapido em alguns computadores, por isso e opcional.
    """

    def __init__(self, config: MonitorConfig) -> None:
        # Guarda configuracao para decidir detector em tempo de execucao.
        self._config = config

        # Detector principal (dlib HOG).
        self._hog_detector = dlib.get_frontal_face_detector()
        self._haar_detector = None

        # Detector alternativo (OpenCV Haar), habilitado por argumento.
        if config.use_haar_detector:
            self._haar_detector = cv2.CascadeClassifier(config.haar_path)

        # Predictor com os 68 pontos faciais.
        self.predictor = dlib.shape_predictor(config.predictor_path)

    @staticmethod
    def validate_assets(config: MonitorConfig) -> None:
        """Valida existencia de arquivos externos necessarios.

        Sem o arquivo de landmarks, nao e possivel calcular EAR/MAR.
        """
        if not os.path.exists(config.predictor_path):
            raise FileNotFoundError(
                f"Arquivo nao encontrado: {config.predictor_path}\n"
                "Baixe o shape_predictor_68_face_landmarks.dat e informe o caminho com --predictor."
            )

        if config.use_haar_detector and not os.path.exists(config.haar_path):
            raise FileNotFoundError(
                f"Arquivo Haar nao encontrado: {config.haar_path}\n"
                "Desative --use-haar ou informe o caminho correto em --haar."
            )

    def detect_faces(self, gray_frame) -> List[dlib.rectangle]:
        """Retorna lista de rostos detectados no frame em escala de cinza."""
        detection_frame = gray_frame
        scale = self._config.detector_scale
        if scale < 1.0:
            detection_frame = cv2.resize(
                gray_frame,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_LINEAR,
            )

        faces: List[dlib.rectangle]

        # Se configurado, usa Haar cascade do OpenCV.
        if self._config.use_haar_detector and self._haar_detector is not None:
            rects_haar = self._haar_detector.detectMultiScale(
                detection_frame,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            faces = [
                dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
                for (x, y, w, h) in rects_haar
            ]
        else:
            # Caso contrario, usa HOG do dlib.
            faces = list(self._hog_detector(detection_frame, 0))

        if scale < 1.0:
            inv_scale = 1.0 / scale
            faces = [
                dlib.rectangle(
                    int(rect.left() * inv_scale),
                    int(rect.top() * inv_scale),
                    int(rect.right() * inv_scale),
                    int(rect.bottom() * inv_scale),
                )
                for rect in faces
            ]

        faces.sort(
            key=lambda rect: max(0, rect.width()) * max(0, rect.height()),
            reverse=True,
        )
        return faces[: self._config.max_faces]

    @staticmethod
    def expand_and_clamp_rect(
        rect: dlib.rectangle,
        frame_shape,
        pad_ratio: float = 0.0,
    ) -> dlib.rectangle:
        """Expande (opcional) a caixa do rosto e limita aos bordas da imagem."""
        height, width = frame_shape[:2]
        pad_w = int(max(0, rect.width()) * pad_ratio)
        pad_h = int(max(0, rect.height()) * pad_ratio)
        left = max(0, rect.left() - pad_w)
        top = max(0, rect.top() - pad_h)
        right = min(width - 1, rect.right() + pad_w)
        bottom = min(height - 1, rect.bottom() + pad_h)
        if right <= left or bottom <= top:
            return rect
        return dlib.rectangle(left, top, right, bottom)

    @staticmethod
    def rect_from_shape(
        shape,
        frame_shape,
        pad_ratio: float = 0.03,
    ) -> dlib.rectangle:
        """Monta bbox a partir dos 68 landmarks (acompanha o rosto entre HOGs)."""
        xs = shape[:, 0]
        ys = shape[:, 1]
        left = int(xs.min())
        right = int(xs.max())
        top = int(ys.min())
        bottom = int(ys.max())
        return FaceLandmarkDetector.expand_and_clamp_rect(
            dlib.rectangle(left, top, right, bottom),
            frame_shape,
            pad_ratio=pad_ratio,
        )
