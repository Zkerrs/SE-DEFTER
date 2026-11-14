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
            if self._haar_detector.empty():
                raise FileNotFoundError(
                    f"Haar cascade invalido ou vazio: {config.haar_path}\n"
                    "Verifique o arquivo XML ou rode install_pi.sh."
                )
            print(f"[DETECTOR] Haar carregado: {config.haar_path}")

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
            upsample = max(0, min(2, int(self._config.hog_upsample)))
            faces = list(self._hog_detector(detection_frame, upsample))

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

    def detect_faces_hog(self, gray_frame) -> List[dlib.rectangle]:
        """HOG dlib (fallback no modo simples quando Haar falha no IR)."""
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

        upsample = max(0, min(2, int(self._config.hog_upsample)))
        faces = list(self._hog_detector(detection_frame, upsample))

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
    def pad_rect(
        rect: dlib.rectangle,
        frame_shape,
        *,
        top_ratio: float = 0.0,
        bottom_ratio: float = 0.0,
        side_ratio: float = 0.0,
    ) -> dlib.rectangle:
        """Expande a caixa com folga diferente por lado.

        O Haar corta logo no queixo. Sem folga extra embaixo, a mandibula
        sai da caixa quando a boca abre e o predictor perde o labio
        inferior - os pontos da boca ficam parados no meio da abertura.
        """
        height, width = frame_shape[:2]
        rect_w = max(0, rect.width())
        rect_h = max(0, rect.height())
        left = max(0, rect.left() - int(rect_w * side_ratio))
        right = min(width - 1, rect.right() + int(rect_w * side_ratio))
        top = max(0, rect.top() - int(rect_h * top_ratio))
        bottom = min(height - 1, rect.bottom() + int(rect_h * bottom_ratio))
        if right <= left or bottom <= top:
            return rect
        return dlib.rectangle(left, top, right, bottom)

    # Conversao medida em 48 rostos (imagens de exemplo do dlib), com
    # Haar e HOG rodando na mesma imagem: a caixa do HOG e ~0.89 da
    # Haar, entra ~0.05 da largura pelos lados e desce ~0.10 da altura.
    _HOG_FROM_HAAR_DX = 0.049
    _HOG_FROM_HAAR_DY = 0.102
    _HOG_FROM_HAAR_W = 0.895
    _HOG_FROM_HAAR_H = 0.894

    @staticmethod
    def haar_to_hog_rect(
        rect: dlib.rectangle,
        frame_shape,
    ) -> dlib.rectangle:
        """Caixa do Haar na geometria que o predictor de 68 pontos espera.

        O shape_predictor foi treinado com as caixas do HOG do dlib. A do
        Haar e maior e termina mais embaixo; usada direto, o predictor
        estica a forma para baixo e a boca cai no queixo - e o quanto ela
        cai muda de rosto para rosto. Recebe a caixa crua do Haar, antes
        de qualquer folga.
        """
        height, width = frame_shape[:2]
        haar_w = float(max(1, rect.width()))
        haar_h = float(max(1, rect.height()))

        left = rect.left() + (FaceLandmarkDetector._HOG_FROM_HAAR_DX * haar_w)
        top = rect.top() + (FaceLandmarkDetector._HOG_FROM_HAAR_DY * haar_h)
        right = left + (FaceLandmarkDetector._HOG_FROM_HAAR_W * haar_w)
        bottom = top + (FaceLandmarkDetector._HOG_FROM_HAAR_H * haar_h)

        left = max(0, int(round(left)))
        top = max(0, int(round(top)))
        right = min(width - 1, int(round(right)))
        bottom = min(height - 1, int(round(bottom)))
        if right <= left or bottom <= top:
            return rect
        return dlib.rectangle(left, top, right, bottom)

    @staticmethod
    def blend_rects(
        prev: dlib.rectangle,
        current: dlib.rectangle,
        alpha: float,
    ) -> dlib.rectangle:
        """Media exponencial entre duas caixas (alpha = peso da nova)."""
        a = min(1.0, max(0.0, alpha))
        left = int(round(((1.0 - a) * prev.left()) + (a * current.left())))
        top = int(round(((1.0 - a) * prev.top()) + (a * current.top())))
        right = int(round(((1.0 - a) * prev.right()) + (a * current.right())))
        bottom = int(
            round(((1.0 - a) * prev.bottom()) + (a * current.bottom()))
        )
        if right <= left or bottom <= top:
            return current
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

    @staticmethod
    def ensure_min_rect(
        rect: dlib.rectangle,
        frame_shape,
        min_w: int = 96,
        min_h: int = 96,
    ) -> dlib.rectangle:
        """Expande caixa centrada se menor que o minimo (evita colapso do predictor)."""
        height, width = frame_shape[:2]
        rect_w = max(0, rect.width())
        rect_h = max(0, rect.height())
        if rect_w >= min_w and rect_h >= min_h:
            return rect

        cx = (rect.left() + rect.right()) // 2
        cy = (rect.top() + rect.bottom()) // 2
        half_w = max(rect_w, min_w) // 2
        half_h = max(rect_h, min_h) // 2
        left = max(0, cx - half_w)
        top = max(0, cy - half_h)
        right = min(width - 1, cx + half_w)
        bottom = min(height - 1, cy + half_h)
        if right <= left or bottom <= top:
            return rect
        return dlib.rectangle(left, top, right, bottom)
