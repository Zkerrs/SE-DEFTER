"""Loop principal de processamento de video e regras de negocio.

Fluxo geral por frame:
1) captura imagem da webcam;
2) detecta rosto e landmarks;
3) calcula metricas (EAR/MAR/Head Pose);
4) aplica regras de sonolencia, bocejo e cabeca baixa;
5) desenha informacoes na tela.
"""

from typing import Optional
import os
import time
import cv2
import numpy as np
from imutils import face_utils

from alerts import AlertManager
from audit import AuditManager
from camera import LibcameraStream
from config import MonitorConfig
from detectors import FaceLandmarkDetector
from metrics import (
    draw_head_pose_axes,
    estimate_head_pose,
    eye_aspect_ratio,
    mouth_aspect_ratio,
)


class DrowsinessMonitor:
    """Coordena captura de video, deteccao e alertas."""

    # Margem no tracking entre rodadas do HOG (evita colapso da bbox).
    _TRACKING_PAD = 0.05
    _STABLE_FACE_MIN = 5
    _STABLE_DRAW_MIN = 8
    # HOG no modo simples no maximo 1x/s (pico de lag quando perde o rosto).
    _HOG_FALLBACK_COOLDOWN = 1.0
    # EMA na bbox do Haar: a caixa crua muda de tamanho a cada frame e faz
    # os 68 landmarks tremerem, porque o recorte do preditor muda junto.
    _RECT_SMOOTH_ALPHA = 0.35
    _RECT_SMOOTH_MIN_IOU = 0.55
    # Teto de seguranca para o congelamento do pitch com a boca aberta.
    _POSE_FREEZE_MAX_SECONDS = 4.0
    # Segunda leitura so da boca. A caixa do predictor corta no queixo;
    # de boca aberta o labio inferior fica no meio da abertura. A folga
    # extra vale apenas para os pontos da boca, olhos e pose nao mudam.
    _MOUTH_REFINE_BOTTOM = 0.12
    # So reengata se o labio ja encostou na borda. Boca fechada fica
    # acima disso e nao paga a segunda leitura.
    _MOUTH_REFINE_GAP = 0.04
    # Mesma faixa em que o repouso para de se adaptar: boca saiu do neutro.
    _MOUTH_REFINE_DELTA = 0.08

    def __init__(self, config: MonitorConfig) -> None:
        # Configuracao carregada via CLI.
        self.config = config

        # Falha cedo caso arquivos externos estejam ausentes.
        FaceLandmarkDetector.validate_assets(config)

        # Dependencias principais do monitor.
        self.detector = FaceLandmarkDetector(config)
        self.alerts = AlertManager()

        # Estado interno do alerta de sonolencia por tempo.
        self.eye_closed_start: Optional[float] = None
        self._eye_closed_paused_total: float = 0.0
        self._eye_closed_pause_begin: Optional[float] = None
        self.drowsy_alert_sent = False
        self.drowsy_events = 0
        self.yawn_events = 0
        self.yawn_active = False
        self.yawn_last_event_ts = 0.0
        self.yawn_open_start: Optional[float] = None
        # EMA do EAR (corta jitter de landmarks/captura).
        self._ear_smooth: Optional[float] = None
        # Abertura normal do olho: o EAR de olho aberto varia demais entre
        # pessoas (e com oculos), entao a regra usa fracao deste valor.
        self._ear_baseline: Optional[float] = None
        self._ear_calib_samples: list = []
        self._ear_calib_start: Optional[float] = None
        self._ear_calibrated = False
        # EMA do MAR (evita reset do timer de bocejo por 1 frame ruidoso).
        self._mar_smooth: Optional[float] = None
        # Repouso do MAR: o valor de boca fechada muda muito de rosto para
        # rosto, entao o bocejo dispara pelo delta, nao pelo valor absoluto.
        self._mar_baseline: Optional[float] = None
        self._mar_calib_samples: list = []
        self._mar_calib_start: Optional[float] = None
        self._mar_calibrated = False
        self._cached_mar_delta: Optional[float] = None

        # Estado interno do alerta de cabeca inclinada para baixo.
        self.head_down_start: Optional[float] = None
        self.head_down_alert_sent = False
        self.head_down_events = 0
        # Calibracao: coleta baseline olhando para a camera, depois delta.
        self._pitch_smooth: Optional[float] = None
        self._pitch_baseline: Optional[float] = None
        self._pitch_calib_samples: list = []
        self._pitch_calib_start: Optional[float] = None
        self._pitch_calibrated = False
        self._cached_pitch_delta: Optional[float] = None
        self._ear_head_suppressed = False
        self._pose_freeze_start: Optional[float] = None
        # FPS so e medido apos a calibracao do head pose (evita pico no grafico).
        self._fps_clock_ready = False

        # Cache do ultimo resultado para reduzir trabalho por frame.
        self._cached_rect = None
        self._smoothed_rect = None
        # Caixa que vai para o predictor (geometria do HOG).
        self._smoothed_pred_rect = None
        self._force_face_detect = False
        self._cached_ear: Optional[float] = None
        self._cached_mar: Optional[float] = None
        self._cached_pitch: Optional[float] = None
        self._cached_yaw: Optional[float] = None
        self._cached_roll: Optional[float] = None
        self._cached_rvec = None
        self._cached_tvec = None
        self._cached_camera_matrix = None
        self._cached_shape = None
        self._cached_left_eye = None
        self._cached_right_eye = None
        self._frame_index = 0
        self._frames_since_face_detect = 0
        self._fps_smoothed = 0.0
        self._missed_detections = 0
        self._max_missed_detections = 8
        self._stable_face_frames = 0
        # Overlay visual (so desenho; nao entra em EAR/MAR/dP).
        self._overlay_left_eye = None
        self._overlay_right_eye = None
        self._overlay_mouth = None
        self._overlay_rvec = None
        self._overlay_tvec = None
        self._overlay_smooth_alpha = self.config.overlay_smooth_alpha
        # Alternavel em tempo de execucao com a tecla "m".
        self._show_metrics = self.config.show_metrics_overlay
        self._window_ready = False
        # Medicao de tempo por etapa (so com --profile).
        self._profile_acc: dict = {}
        self._profile_frames = 0
        self._profile_last_report = 0.0
        self._last_frame_shape: Optional[tuple] = None
        self._run_start_time: Optional[float] = None
        self._last_rect_count = 0
        # A caixa atual veio do Haar? So nesse caso ela e convertida para
        # a geometria do HOG antes de ir para o predictor.
        self._last_rect_from_haar = bool(config.use_haar_detector)
        self._last_hog_fallback_ts = 0.0
        # CLAHE para HOG e predictor no IR (mesmo frame de entrada).
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        self.audit = AuditManager(self.config.to_audit_config())

    def _extract_ear(self, shape):
        """Calcula EAR medio entre olho esquerdo e direito.

        Retorna:
            ear_medio, pontos_olho_esquerdo, pontos_olho_direito
        """
        # Faixas de indices dos olhos no conjunto de 68 landmarks.
        left_start, left_end = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        right_start, right_end = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

        left_eye = shape[left_start:left_end]
        right_eye = shape[right_start:right_end]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2.0
        return ear, left_eye, right_eye

    @staticmethod
    def _rect_iou(rect_a, rect_b) -> float:
        """Intersecao sobre uniao entre duas caixas dlib."""
        x_left = max(rect_a.left(), rect_b.left())
        y_top = max(rect_a.top(), rect_b.top())
        x_right = min(rect_a.right(), rect_b.right())
        y_bottom = min(rect_a.bottom(), rect_b.bottom())
        if x_right <= x_left or y_bottom <= y_top:
            return 0.0
        inter = (x_right - x_left) * (y_bottom - y_top)
        area_a = max(0, rect_a.width()) * max(0, rect_a.height())
        area_b = max(0, rect_b.width()) * max(0, rect_b.height())
        union = area_a + area_b - inter
        if union <= 0:
            return 0.0
        return inter / float(union)

    @staticmethod
    def _rect_area(rect) -> float:
        return float(max(0, rect.width()) * max(0, rect.height()))

    @staticmethod
    def _shape_touches_rect_edge(shape, rect, margin_ratio: float = 0.04) -> bool:
        """Landmarks na borda significam que a caixa ficou velha.

        Acontece quando a cabeca se move mais rapido que o stride do
        Haar; e o sinal para reengatar a deteccao no frame seguinte.
        """
        margin_x = max(2, int(max(0, rect.width()) * margin_ratio))
        margin_y = max(2, int(max(0, rect.height()) * margin_ratio))
        xs = shape[:, 0]
        ys = shape[:, 1]
        return bool(
            xs.min() < (rect.left() + margin_x)
            or xs.max() > (rect.right() - margin_x)
            or ys.min() < (rect.top() + margin_y)
            or ys.max() > (rect.bottom() - margin_y)
        )

    def _smooth_face_rect(self, rect):
        """Estabiliza a bbox entre frames enquanto for o mesmo rosto.

        IoU baixa significa rosto novo ou salto real: aceita a caixa crua
        para nao arrastar o retangulo atras do movimento.
        """
        prev = self._smoothed_rect
        if prev is not None:
            if self._rect_iou(rect, prev) >= self._RECT_SMOOTH_MIN_IOU:
                rect = FaceLandmarkDetector.blend_rects(
                    prev, rect, self._RECT_SMOOTH_ALPHA
                )
            else:
                self._reset_overlay_state()
        self._smoothed_rect = rect
        return rect

    def _smooth_pred_rect(self, rect):
        """Mesma estabilizacao da caixa de tracking, para a do predictor."""
        prev = self._smoothed_pred_rect
        if prev is not None and self._rect_iou(rect, prev) >= self._RECT_SMOOTH_MIN_IOU:
            rect = FaceLandmarkDetector.blend_rects(
                prev, rect, self._RECT_SMOOTH_ALPHA
            )
        self._smoothed_pred_rect = rect
        return rect

    def _mouth_needs_second_pass(self, rect, shape) -> bool:
        """Boca encostada na caixa, ou ja abrindo alem do repouso."""
        mouth_bottom = float(np.max(shape[48:60, 1]))
        height = max(1, int(rect.height()))
        gap = float(rect.bottom()) - mouth_bottom
        if gap < self._MOUTH_REFINE_GAP * height:
            return True
        prev = self._cached_mar_delta
        if prev is not None and prev >= self._MOUTH_REFINE_DELTA:
            return True
        if self._mar_baseline is None:
            return False
        return (
            mouth_aspect_ratio(shape) - float(self._mar_baseline)
        ) >= self._MOUTH_REFINE_DELTA

    def _refined_mouth_rejected(self, original, refined) -> bool:
        """Descarta a segunda leitura se a boca saltou ou fechou sozinha."""
        old_w = float(
            np.hypot(
                original[54, 0] - original[48, 0],
                original[54, 1] - original[48, 1],
            )
        )
        new_w = float(
            np.hypot(
                refined[54, 0] - refined[48, 0],
                refined[54, 1] - refined[48, 1],
            )
        )
        if old_w < 2.0 or new_w < 0.70 * old_w or new_w > 1.40 * old_w:
            return True
        old_cx = float(original[48:60, 0].mean())
        new_cx = float(refined[48:60, 0].mean())
        if abs(new_cx - old_cx) > 0.35 * old_w:
            return True
        old_mar = mouth_aspect_ratio(original)
        mixed = np.array(original, copy=True)
        mixed[48:68] = refined[48:68]
        new_mar = mouth_aspect_ratio(mixed)
        if old_mar > 0.05 and new_mar < old_mar * 0.75:
            return True
        return False

    def _refine_mouth_landmarks(self, gray, pred_rect, shape):
        """Relê so a boca com folga embaixo, quando a caixa esta curta.

        A primeira leitura (olhos, nariz, pose) fica. Se a segunda boca
        saltar para o lado ou encolher a abertura, a primeira permanece.
        """
        if pred_rect is None or shape is None or len(shape) < 68:
            return shape
        if not self._mouth_needs_second_pass(pred_rect, shape):
            return shape
        mouth_rect = FaceLandmarkDetector.pad_rect(
            pred_rect,
            gray.shape,
            bottom_ratio=self._MOUTH_REFINE_BOTTOM,
        )
        if int(mouth_rect.bottom()) <= int(pred_rect.bottom()) + 1:
            return shape
        refined = face_utils.shape_to_np(
            self.detector.predictor(gray, mouth_rect)
        )
        if refined is None or len(refined) < 68:
            return shape
        if self._refined_mouth_rejected(shape, refined):
            return shape
        out = np.array(shape, copy=True)
        out[48:68] = refined[48:68]
        return out

    def _hog_rect_acceptable(self, hog_rect, cached_rect) -> bool:
        """Rejeita saltos absurdos do HOG no IR (nao bloqueia movimento normal)."""
        if cached_rect is None:
            return True
        iou = self._rect_iou(hog_rect, cached_rect)
        cached_area = self._rect_area(cached_rect)
        if cached_area <= 0:
            return True
        area_ratio = self._rect_area(hog_rect) / cached_area
        if iou < 0.15:
            return False
        if area_ratio > 2.0 or area_ratio < 0.5:
            return False
        return True

    @staticmethod
    def _shape_span(shape) -> tuple:
        xs = shape[:, 0]
        ys = shape[:, 1]
        return float(xs.max() - xs.min()), float(ys.max() - ys.min())

    @staticmethod
    def _shape_bbox_area(shape) -> float:
        width, height = DrowsinessMonitor._shape_span(shape)
        return width * height

    def _is_shape_collapsed(self, shape, min_span: float = 48.0) -> bool:
        """True se a bbox dos landmarks ficou minuscula (pontos amontoados)."""
        width, height = self._shape_span(shape)
        return width < min_span or height < min_span

    def _shape_shrank_too_much(self, shape) -> bool:
        """True se a area caiu mais de 40% vs o shape anterior."""
        if self._cached_shape is None:
            return False
        old_area = self._shape_bbox_area(self._cached_shape)
        if old_area <= 0:
            return False
        ratio = self._shape_bbox_area(shape) / old_area
        return ratio < 0.6

    def _pick_best_hog_rect(self, rects, reference_rect):
        """Escolhe a caixa HOG com maior IoU ao cache (ou a maior se sem cache)."""
        if not rects:
            return None
        if reference_rect is None:
            return rects[0]
        return max(rects, key=lambda rect: self._rect_iou(rect, reference_rect))

    def _clahe_on_rect(self, gray: np.ndarray, rect) -> np.ndarray:
        """CLAHE so no recorte do rosto.

        No frame inteiro custa alguns ms por frame na Pi; o predictor so
        olha dentro da bbox, entao realcar o resto e desperdicio.
        """
        top = max(0, rect.top())
        left = max(0, rect.left())
        bottom = min(gray.shape[0], rect.bottom() + 1)
        right = min(gray.shape[1], rect.right() + 1)
        if (bottom - top) < 16 or (right - left) < 16:
            return gray
        out = gray.copy()
        out[top:bottom, left:right] = self._clahe.apply(
            gray[top:bottom, left:right]
        )
        return out

    def _preprocess_gray(self, gray: np.ndarray) -> np.ndarray:
        """CLAHE opcional para HOG/predictor no IR."""
        if not self.config.use_clahe:
            return gray
        return self._clahe.apply(gray)

    def _commit_face_detection(
        self,
        frame,
        shape,
        rect,
        current_frame_time: float,
        *,
        track_rect_from_shape: bool,
        gray_shape,
    ) -> bool:
        """Atualiza cache, metricas, desenho e alertas apos landmarks validos.

        Retorna True se um evento de sonolencia foi registrado neste frame.
        """
        ear_raw, left_eye, right_eye = self._extract_ear(shape)
        if self._ear_smooth is None:
            self._ear_smooth = ear_raw
        else:
            a = self.config.ear_smooth_alpha
            self._ear_smooth = ((1.0 - a) * self._ear_smooth) + (a * ear_raw)
        ear = self._ear_smooth
        mar = mouth_aspect_ratio(shape)
        if self._mar_smooth is None:
            self._mar_smooth = mar
        else:
            a = self.config.mar_smooth_alpha
            self._mar_smooth = ((1.0 - a) * self._mar_smooth) + (a * mar)
        mar = self._mar_smooth
        pose = estimate_head_pose(shape, frame.shape)

        if track_rect_from_shape:
            self._cached_rect = FaceLandmarkDetector.rect_from_shape(
                shape,
                gray_shape,
                pad_ratio=0.03,
            )
        else:
            self._cached_rect = rect
        self._cached_ear = ear
        self._cached_mar = mar
        self._cached_shape = shape
        self._cached_left_eye = left_eye
        self._cached_right_eye = right_eye
        if pose is not None:
            (
                pitch,
                yaw,
                roll,
                rvec,
                tvec,
                camera_matrix,
            ) = pose
            self._cached_pitch = pitch
            self._cached_yaw = yaw
            self._cached_roll = roll
            self._cached_rvec = rvec
            self._cached_tvec = tvec
            self._cached_camera_matrix = camera_matrix
        else:
            self._cached_pitch = None
            self._cached_yaw = None
            self._cached_roll = None
            self._cached_rvec = None
            self._cached_tvec = None
            self._cached_camera_matrix = None
        self._missed_detections = 0
        self._stable_face_frames += 1

        self._draw_landmarks(frame, left_eye, right_eye, shape)
        self._update_ear_calibration(ear)
        # Antes do pitch: o congelamento com a boca aberta le este delta.
        mar_delta = self._update_mar_calibration(mar)
        self._update_pitch_calibration(self._cached_pitch)
        drowsy_event_triggered = self._handle_drowsiness(frame, ear, ear_raw)
        if drowsy_event_triggered:
            self.audit.register_event(
                event_type="sonolencia",
                event_ts=current_frame_time,
                fps_hint=self._fps_smoothed,
            )
        yawn_event_triggered = self._handle_yawn(frame, mar_delta)
        if yawn_event_triggered:
            self.audit.register_event(
                event_type="bocejo",
                event_ts=current_frame_time,
                fps_hint=self._fps_smoothed,
            )
        head_down_triggered = self._handle_head_down(frame)
        if head_down_triggered:
            self.audit.register_event(
                event_type="cabeca_baixa",
                event_ts=current_frame_time,
                fps_hint=self._fps_smoothed,
            )
        return drowsy_event_triggered

    def _detect_faces_simple(self, gray: np.ndarray) -> tuple:
        """Detecta rosto no modo simples: gray cru -> CLAHE -> HOG (raro).

        HOG no maximo 1x por segundo: evita o pico de travamento quando
        o Haar nao acha rosto por alguns frames.
        """
        gray_proc = gray
        rects = self.detector.detect_faces(gray_proc)
        if not rects:
            gray_clahe = self._clahe.apply(gray)
            rects = self.detector.detect_faces(gray_clahe)
            if rects:
                gray_proc = gray_clahe

        self._last_rect_from_haar = bool(rects) and self.config.use_haar_detector

        if not rects and self.config.use_haar_detector:
            now = time.perf_counter()
            if (now - self._last_hog_fallback_ts) >= self._HOG_FALLBACK_COOLDOWN:
                self._last_hog_fallback_ts = now
                gray_clahe = self._clahe.apply(gray)
                rects = self.detector.detect_faces_hog(gray_clahe)
                if rects:
                    gray_proc = gray_clahe
                    # Caixa do HOG: ja esta na geometria do predictor.
                    self._last_rect_from_haar = False

        self._last_rect_count = len(rects) if rects else 0
        return rects, gray_proc

    def _process_simple_detection(
        self, frame, gray, current_frame_time: float
    ) -> None:
        """Modo funcionando/: Haar periodico, predictor em todo frame.

        O Haar domina o custo do frame, mas o rosto nao se teleporta: a
        caixa e reaproveitada por alguns frames enquanto os 68 pontos e
        as metricas continuam sendo recalculados sempre. Se os landmarks
        encostarem na borda da caixa, ela envelheceu e o Haar roda ja no
        frame seguinte, sem esperar o stride.
        """
        self._frames_since_face_detect += 1
        should_detect = (
            self._smoothed_rect is None
            or self._force_face_detect
            or self._frames_since_face_detect
            >= self.config.face_detect_stride
        )

        gray_proc = gray
        if should_detect:
            self._frames_since_face_detect = 0
            self._force_face_detect = False
            rects, gray_proc = self._detect_faces_simple(gray)
            if not rects:
                self._stable_face_frames = 0
                self._missed_detections += 1
                if self._missed_detections > self._max_missed_detections:
                    self._clear_detection_cache()
                return
            rect = FaceLandmarkDetector.pad_rect(
                rects[0],
                gray_proc.shape,
                top_ratio=self.config.face_pad_top,
                bottom_ratio=self.config.face_pad_bottom,
                side_ratio=self.config.face_pad_side,
            )
            # Caixa na janela ou quadrado no nariz: nao substitui o rosto
            # que ja estava valendo. _smooth_face_rect aceitaria o salto.
            kept_previous = False
            if (
                self._smoothed_rect is not None
                and not self._hog_rect_acceptable(rect, self._smoothed_rect)
            ):
                self._missed_detections += 1
                self._force_face_detect = True
                if self._missed_detections > self._max_missed_detections:
                    self._clear_detection_cache()
                    return
                rect = self._smoothed_rect
                pred_rect = self._smoothed_pred_rect or rect
                kept_previous = True
            else:
                rect = self._smooth_face_rect(rect)
                # A caixa com folga serve para seguir o rosto entre deteccoes;
                # o predictor recebe a geometria do HOG, senao a boca
                # escorrega para o queixo. Sai da deteccao crua: a com folga
                # pode ter sido cortada na borda da imagem.
                pred_rect = rects[0]
                if self._last_rect_from_haar:
                    pred_rect = FaceLandmarkDetector.haar_to_hog_rect(
                        pred_rect, gray_proc.shape
                    )
                pred_rect = self._smooth_pred_rect(pred_rect)
        else:
            kept_previous = False
            rect = self._smoothed_rect
            pred_rect = self._smoothed_pred_rect or rect

        if self.config.predictor_clahe and gray_proc is gray:
            gray_proc = self._clahe_on_rect(gray, rect)
        shape = self.detector.predictor(gray_proc, pred_rect)
        shape = face_utils.shape_to_np(shape)
        shape = self._refine_mouth_landmarks(gray_proc, pred_rect, shape)
        if self._shape_touches_rect_edge(shape, rect):
            self._force_face_detect = True
        # O commit zera a contagem de perdas. Na recusa ela precisa
        # continuar, senao 8 saltos seguidos nunca limpam o cache.
        missed_after_reject = self._missed_detections if kept_previous else 0
        self._commit_face_detection(
            frame,
            shape,
            rect,
            current_frame_time,
            track_rect_from_shape=False,
            gray_shape=gray_proc.shape,
        )
        if kept_previous:
            self._missed_detections = missed_after_reject
            self._force_face_detect = True

    def _process_advanced_detection(
        self, frame, gray, current_frame_time: float
    ) -> None:
        """Modo HOG com stride, cache de bbox e filtros anti-salto."""
        gray_proc = self._preprocess_gray(gray)
        self._frames_since_face_detect += 1
        should_detect = (
            self._cached_rect is None
            or (
                self._frames_since_face_detect
                >= self.config.face_detect_stride
            )
        )

        rect = None
        if should_detect:
            rects_clahe = self.detector.detect_faces(gray_proc)
            hog_rect = self._pick_best_hog_rect(
                rects_clahe, self._cached_rect
            )
            if not rects_clahe:
                rects_plain = self.detector.detect_faces(gray)
                hog_rect = self._pick_best_hog_rect(
                    rects_plain, self._cached_rect
                )
            hog_rejected = (
                hog_rect is not None
                and self._cached_rect is not None
                and not self._hog_rect_acceptable(
                    hog_rect, self._cached_rect
                )
            )

            self._frames_since_face_detect = 0
            if hog_rect is not None and not hog_rejected:
                if (
                    self._cached_rect is not None
                    and self._rect_iou(hog_rect, self._cached_rect) < 0.5
                ):
                    self._reset_overlay_state()
                rect = hog_rect
            elif self._cached_rect is not None:
                rect = FaceLandmarkDetector.expand_and_clamp_rect(
                    self._cached_rect,
                    gray_proc.shape,
                    pad_ratio=self._TRACKING_PAD,
                )
        elif self._cached_rect is not None:
            rect = FaceLandmarkDetector.expand_and_clamp_rect(
                self._cached_rect,
                gray_proc.shape,
                pad_ratio=self._TRACKING_PAD,
            )

        if rect is None:
            self._stable_face_frames = 0
            self._missed_detections += 1
            if self._missed_detections > self._max_missed_detections:
                self._clear_detection_cache()
            return

        rect = FaceLandmarkDetector.ensure_min_rect(rect, gray_proc.shape)
        shape = self.detector.predictor(gray_proc, rect)
        shape = face_utils.shape_to_np(shape)

        shape_rejected = (
            self._is_shape_collapsed(shape)
            or self._shape_shrank_too_much(shape)
        )
        if shape_rejected:
            self._stable_face_frames = 0
            self._missed_detections += 1
            self._frames_since_face_detect = self.config.face_detect_stride
            if (
                self._cached_shape is not None
                and self._cached_left_eye is not None
                and self._cached_right_eye is not None
                and self._cached_ear is not None
                and self._cached_mar is not None
            ):
                self._draw_landmarks(
                    frame,
                    self._cached_left_eye,
                    self._cached_right_eye,
                    self._cached_shape,
                )
                self._update_pitch_calibration(self._cached_pitch)
                drowsy_event_triggered = self._handle_drowsiness(
                    frame,
                    self._cached_ear,
                    self._cached_ear,
                )
                if drowsy_event_triggered:
                    self.audit.register_event(
                        event_type="sonolencia",
                        event_ts=current_frame_time,
                        fps_hint=self._fps_smoothed,
                    )
                yawn_event_triggered = self._handle_yawn(
                    frame, self._cached_mar_delta
                )
                if yawn_event_triggered:
                    self.audit.register_event(
                        event_type="bocejo",
                        event_ts=current_frame_time,
                        fps_hint=self._fps_smoothed,
                    )
                head_down_triggered = self._handle_head_down(frame)
                if head_down_triggered:
                    self.audit.register_event(
                        event_type="cabeca_baixa",
                        event_ts=current_frame_time,
                        fps_hint=self._fps_smoothed,
                    )
            if self._missed_detections > self._max_missed_detections:
                self._clear_detection_cache()
            return

        shape = self._refine_mouth_landmarks(gray_proc, rect, shape)
        self._commit_face_detection(
            frame,
            shape,
            rect,
            current_frame_time,
            track_rect_from_shape=True,
            gray_shape=gray_proc.shape,
        )

    def _reset_calibration(self) -> None:
        """Recalibra olho, boca e head pose na pose atual (tecla r).

        A sessao segue: tempo, contadores, grafico, CSV e clips ja
        gravados permanecem. So as referencias de repouso sao medidas
        de novo.
        """
        self._reset_ear_calibration()
        self._reset_mar_calibration()
        self._pitch_calibrated = False
        self._pitch_calib_start = None
        self._pitch_calib_samples = []
        self._pitch_baseline = None
        self._pitch_smooth = None
        self._cached_pitch_delta = None
        self._fps_smoothed = 0.0
        self._fps_clock_ready = False
        self.yawn_last_event_ts = 0.0
        self.head_down_start = None
        self.head_down_alert_sent = False
        self._ear_head_suppressed = False
        print(
            "[CALIBRACAO] Recalibrando olho, boca e head pose. "
            "Sessao mantida "
            f"(sonolencia={self.drowsy_events}, "
            f"bocejo={self.yawn_events}, "
            f"cabeca_baixa={self.head_down_events}). "
            "Olhe para a camera com o rosto estavel, olhos abertos e boca fechada."
        )

    def _smooth_overlay_array(self, previous, current):
        """EMA so para desenho. Nao altera as metricas."""
        current_arr = np.asarray(current, dtype=np.float32)
        if previous is None or previous.shape != current_arr.shape:
            return current_arr
        if self._overlay_smooth_alpha <= 0.0:
            return current_arr
        a = self._overlay_smooth_alpha
        return ((1.0 - a) * previous) + (a * current_arr)

    def _profile_mark(self, stage: str, start: float) -> float:
        """Acumula o tempo da etapa e devolve o instante atual."""
        now = time.perf_counter()
        self._profile_acc[stage] = (
            self._profile_acc.get(stage, 0.0) + (now - start)
        )
        return now

    def _profile_report(self) -> None:
        """Imprime a media por etapa a cada 5s e zera os acumuladores."""
        now = time.perf_counter()
        if self._profile_last_report == 0.0:
            self._profile_last_report = now
            return
        if (now - self._profile_last_report) < 5.0:
            return

        frames = max(1, self._profile_frames)
        total = sum(self._profile_acc.values()) / frames * 1000.0
        partes = "  ".join(
            f"{nome} {valor / frames * 1000.0:.1f}ms"
            for nome, valor in sorted(
                self._profile_acc.items(), key=lambda kv: -kv[1]
            )
        )
        print(
            f"[PROFILE] {frames / (now - self._profile_last_report):.1f} fps | "
            f"total {total:.1f}ms/frame | {partes}"
        )
        self._profile_acc = {}
        self._profile_frames = 0
        self._profile_last_report = now

    def _setup_display_window(self, frame) -> None:
        """Abre a janela ja no tamanho pedido, uma unica vez.

        Quem amplia e o gerenciador de janelas, nao o OpenCV: nada de
        cv2.resize por frame, entao a janela maior nao custa FPS.
        """
        if self._window_ready or self.config.headless:
            return
        self._window_ready = True
        target = self.config.display_width
        width = frame.shape[1]
        cv2.namedWindow(self.config.window_title, cv2.WINDOW_NORMAL)
        if target > 0 and width > 0:
            height = int(round(frame.shape[0] * (target / float(width))))
            cv2.resizeWindow(self.config.window_title, target, height)

    def _reset_overlay_state(self) -> None:
        """Limpa estado do EMA visual (apos HOG relock ou perda de rosto)."""
        self._overlay_left_eye = None
        self._overlay_right_eye = None
        self._overlay_mouth = None
        self._overlay_rvec = None
        self._overlay_tvec = None

    def _draw_landmarks(self, frame, left_eye, right_eye, shape) -> None:
        """Desenha contornos de referencia para depuracao visual."""
        if not self.config.show_landmarks:
            return

        use_smooth = (
            self._overlay_smooth_alpha > 0.0
            and self._stable_face_frames >= self._STABLE_DRAW_MIN
        )
        if use_smooth:
            self._overlay_left_eye = self._smooth_overlay_array(
                self._overlay_left_eye, left_eye
            )
            self._overlay_right_eye = self._smooth_overlay_array(
                self._overlay_right_eye, right_eye
            )
            self._overlay_mouth = self._smooth_overlay_array(
                self._overlay_mouth, shape[48:60]
            )
            left_eye_draw = np.round(self._overlay_left_eye).astype(np.int32)
            right_eye_draw = np.round(self._overlay_right_eye).astype(np.int32)
            mouth_draw = np.round(self._overlay_mouth).astype(np.int32)
        else:
            left_eye_draw = np.asarray(left_eye, dtype=np.int32)
            right_eye_draw = np.asarray(right_eye, dtype=np.int32)
            mouth_draw = np.asarray(shape[48:60], dtype=np.int32)

        left_eye_hull = cv2.convexHull(left_eye_draw)
        right_eye_hull = cv2.convexHull(right_eye_draw)
        mouth_hull = cv2.convexHull(mouth_draw)

        cv2.drawContours(frame, [left_eye_hull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [right_eye_hull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [mouth_hull], -1, (0, 255, 0), 1)

        if (
            self._cached_rvec is not None
            and self._cached_tvec is not None
            and self._cached_camera_matrix is not None
        ):
            self._overlay_rvec = self._smooth_overlay_array(
                self._overlay_rvec, self._cached_rvec
            )
            self._overlay_tvec = self._smooth_overlay_array(
                self._overlay_tvec, self._cached_tvec
            )
            draw_head_pose_axes(
                frame,
                self._overlay_rvec.astype(np.float64),
                self._overlay_tvec.astype(np.float64),
                self._cached_camera_matrix,
            )

    def _ear_suppressed_by_head_pose(self) -> bool:
        """Pausa sonolencia por EAR quando dP indica cabeca abaixada."""
        if not self._pitch_calibrated or self._cached_pitch_delta is None:
            self._ear_head_suppressed = False
            return False

        delta = self._cached_pitch_delta
        enter_thresh = self.config.ear_suppress_pitch_delta
        exit_thresh = enter_thresh - self.config.ear_suppress_pitch_release_margin

        if not self._ear_head_suppressed:
            self._ear_head_suppressed = delta > enter_thresh
        else:
            self._ear_head_suppressed = delta > exit_thresh

        return self._ear_head_suppressed

    def _handle_drowsiness(
        self, frame, ear: float, ear_raw: Optional[float] = None
    ) -> bool:
        """Regra de sonolencia: EAR baixo por um tempo continuo.

        Entrada e saida vem de _ear_thresholds(), relativos a abertura
        normal do olho medida na calibracao. A histerese evita zerar o
        timer com um unico frame ruidoso.
        Pausada quando dP indica cabeca abaixada (evita falso EAR por angulo).
        """
        # Sem baseline de olho aberto o limiar absoluto dispara sozinho
        # no r (oculos / EAR de repouso perto de 0.27).
        if not self._ear_calibrated:
            return False

        if self._ear_suppressed_by_head_pose():
            if (
                self.eye_closed_start is not None
                and self._eye_closed_pause_begin is None
            ):
                self._eye_closed_pause_begin = time.perf_counter()
            return False

        if self._eye_closed_pause_begin is not None:
            self._eye_closed_paused_total += (
                time.perf_counter() - self._eye_closed_pause_begin
            )
            self._eye_closed_pause_begin = None

        enter_thresh, exit_thresh = self._ear_thresholds()
        decision_ear = ear
        if self.eye_closed_start is not None and ear_raw is not None:
            decision_ear = min(ear, ear_raw)

        if self.eye_closed_start is None:
            is_closed = decision_ear < enter_thresh
        else:
            is_closed = decision_ear < exit_thresh

        if is_closed:
            if self.eye_closed_start is None:
                self.eye_closed_start = time.perf_counter()
                self._eye_closed_paused_total = 0.0
                self._eye_closed_pause_begin = None

            closed_time = (
                time.perf_counter()
                - self.eye_closed_start
                - self._eye_closed_paused_total
            )
            if closed_time < self.config.eye_closed_seconds:
                cv2.putText(
                    frame,
                    (
                        f"Sonolencia... {closed_time:.1f}/"
                        f"{self.config.eye_closed_seconds:.1f}s"
                    ),
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )
                return False

            if closed_time >= self.config.eye_closed_seconds:
                cv2.putText(
                    frame,
                    "ALERTA DE SONOLENCIA!",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

                if not self.drowsy_alert_sent:
                    self.drowsy_events += 1
                    self.drowsy_alert_sent = True
                    self.alerts.trigger_async(
                        "Acorde! Sinais de sonolencia detectados."
                    )
                    return True
        else:
            self.eye_closed_start = None
            self._eye_closed_paused_total = 0.0
            self._eye_closed_pause_begin = None
            self.drowsy_alert_sent = False
        return False

    def _update_ear_calibration(self, ear: float) -> None:
        """Mede a abertura normal do olho nos primeiros segundos.

        Usa percentil 75 em vez de mediana: se a pessoa piscar durante a
        calibracao, as amostras baixas nao puxam o repouso para baixo.
        """
        if self._ear_calibrated:
            return

        now = time.perf_counter()
        if self._stable_face_frames < self._STABLE_FACE_MIN:
            self._ear_calib_start = None
            self._ear_calib_samples = []
            return
        if self._ear_calib_start is None:
            self._ear_calib_start = now
        self._ear_calib_samples.append(ear)
        if (now - self._ear_calib_start) < self.config.head_pose_calib_seconds:
            return

        self._ear_baseline = float(np.percentile(self._ear_calib_samples, 75))
        self._ear_calibrated = True
        enter, _ = self._ear_thresholds()
        print(
            f"[OLHO] EAR de olho aberto: {self._ear_baseline:.3f} "
            f"(n={len(self._ear_calib_samples)}, conta fechado abaixo de "
            f"{enter:.3f})"
        )

    def _ear_thresholds(self) -> tuple:
        """Limiares de entrada/saida do olho fechado.

        Relativos a abertura medida; cai no limiar absoluto so enquanto a
        calibracao nao terminou.
        """
        if self._ear_baseline is None:
            enter = self.config.eye_ar_thresh
            return enter, enter + self.config.eye_ar_release_margin
        ratio = self.config.eye_open_ratio_thresh
        enter = self._ear_baseline * ratio
        exit_thresh = self._ear_baseline * (
            ratio + self.config.eye_ratio_release_margin
        )
        return enter, exit_thresh

    def _reset_ear_calibration(self) -> None:
        """Reancora a abertura normal do olho e zera o timer de sonolencia."""
        self._ear_calibrated = False
        self._ear_baseline = None
        self._ear_calib_start = None
        self._ear_calib_samples = []
        self._ear_smooth = None
        self.eye_closed_start = None
        self._eye_closed_paused_total = 0.0
        self._eye_closed_pause_begin = None
        self.drowsy_alert_sent = False

    def _update_mar_calibration(self, mar: float) -> Optional[float]:
        """Mede o MAR de boca fechada e devolve o quanto subiu dele.

        Mesma ideia do head pose: fase 1 coleta amostras com o rosto
        estavel, fase 2 trabalha com o delta. Assim o bocejo nao depende
        da espessura do labio nem da distancia da camera.
        """
        now = time.perf_counter()
        if not self._mar_calibrated:
            if self._stable_face_frames < self._STABLE_FACE_MIN:
                self._mar_calib_start = None
                self._mar_calib_samples = []
                self._cached_mar_delta = 0.0
                return 0.0
            if self._mar_calib_start is None:
                self._mar_calib_start = now
            self._mar_calib_samples.append(mar)
            if (now - self._mar_calib_start) >= self.config.head_pose_calib_seconds:
                self._mar_baseline = float(np.median(self._mar_calib_samples))
                self._mar_calibrated = True
                print(
                    f"[BOCEJO] MAR de repouso: {self._mar_baseline:.3f} "
                    f"(n={len(self._mar_calib_samples)}, dispara em "
                    f"{self._mar_baseline + self.config.mar_delta_thresh:.3f})"
                )
            self._cached_mar_delta = 0.0
            return 0.0

        delta = mar - self._mar_baseline
        # Adaptacao lenta so com a boca fechada, para acompanhar mudanca de
        # distancia da camera sem "comer" o sinal do bocejo.
        if (
            self.yawn_open_start is None
            and abs(delta) < self.config.mar_baseline_idle_band
        ):
            a = self.config.mar_baseline_alpha
            self._mar_baseline = ((1.0 - a) * self._mar_baseline) + (a * mar)
            delta = mar - self._mar_baseline

        self._cached_mar_delta = delta
        return delta

    def _effective_mar_thresh(self) -> float:
        """MAR absoluto equivalente ao limiar relativo (grafico da auditoria)."""
        baseline = self._mar_baseline if self._mar_baseline is not None else 0.30
        return baseline + self.config.mar_delta_thresh

    def _reset_mar_calibration(self, seed: Optional[float] = None) -> None:
        """Reancora o MAR de repouso e destrava o timer de bocejo."""
        self._mar_calibrated = seed is not None
        self._mar_baseline = seed
        self._mar_calib_start = None
        self._mar_calib_samples = []
        self._cached_mar_delta = None
        self.yawn_open_start = None
        self.yawn_active = False

    def _handle_yawn(self, frame, mar_delta: Optional[float]) -> bool:
        """Regra de bocejo pelo MAR relativo ao repouso calibrado.

        Entrada: delta > mar_delta_thresh.
        Saida (histerese): delta <= mar_delta_thresh - mar_release_margin.
        Precisa manter abertura por yawn_open_seconds + cooldown entre episodios.
        """
        if not self._mar_calibrated or mar_delta is None:
            return False

        enter_thresh = self.config.mar_delta_thresh
        exit_thresh = enter_thresh - self.config.mar_release_margin

        if self.yawn_open_start is None:
            is_yawning = mar_delta > enter_thresh
        else:
            is_yawning = mar_delta > exit_thresh

        if not is_yawning:
            self.yawn_active = False
            self.yawn_open_start = None
            return False

        now = time.perf_counter()
        if self.yawn_open_start is None:
            self.yawn_open_start = now

        open_time = now - self.yawn_open_start
        if open_time > self.config.yawn_max_seconds:
            # Ninguem boceja tanto: o repouso medido estava errado.
            # Reancora no MAR atual em vez de deixar o alerta travado.
            if self._mar_baseline is not None and self._cached_mar is not None:
                print(
                    f"[BOCEJO] Alerta longo demais ({open_time:.0f}s). "
                    f"Reancorando repouso em {self._cached_mar:.3f}."
                )
                self._reset_mar_calibration(seed=self._cached_mar)
            else:
                self._reset_mar_calibration()
            return False
        if open_time < self.config.yawn_open_seconds:
            cv2.putText(
                frame,
                f"Bocejo... {open_time:.1f}/{self.config.yawn_open_seconds:.1f}s",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2,
            )
            return False

        cv2.putText(
            frame,
            "ALERTA DE BOCEJO!",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
        )
        can_count_new_event = (
            (not self.yawn_active)
            and (now - self.yawn_last_event_ts >= self.config.yawn_cooldown_seconds)
        )
        if can_count_new_event:
            self.yawn_events += 1
            self.yawn_active = True
            self.yawn_last_event_ts = now
            self.alerts.trigger_async("Bocejo detectado. Faca uma pausa curta.")
            return True
        return False

    def _pose_freeze_active(self) -> bool:
        """Boca aberta desloca o queixo (shape[8]), que entra no pitch.

        Enquanto o bocejo dura, segura o ultimo delta em vez de ler um
        valor contaminado pela mandibula. O teto de tempo evita travar o
        head pose de vez caso o MAR fique alto por outro motivo.
        """
        mar_delta = self._cached_mar_delta
        if mar_delta is None or mar_delta < self.config.pose_freeze_mar_delta:
            self._pose_freeze_start = None
            return False
        if self._cached_pitch_delta is None:
            self._pose_freeze_start = None
            return False
        now = time.perf_counter()
        if self._pose_freeze_start is None:
            self._pose_freeze_start = now
        return (now - self._pose_freeze_start) < self._POSE_FREEZE_MAX_SECONDS

    def _update_pitch_calibration(self, pitch: Optional[float]) -> Optional[float]:
        """Suaviza pitch e calibra baseline da postura natural.

        Fase 1: coleta amostras olhando para a camera (calib_seconds).
        Fase 2: delta = pitch_suave - baseline; baseline so se adapta
        quando o usuario esta perto do neutro (nao absorve o ninar).
        """
        if pitch is None:
            self._cached_pitch_delta = None
            self._pose_freeze_start = None
            return None

        if self._pose_freeze_active():
            return self._cached_pitch_delta

        if self._pitch_smooth is None:
            self._pitch_smooth = pitch
        else:
            a = self.config.pitch_smooth_alpha
            self._pitch_smooth = ((1.0 - a) * self._pitch_smooth) + (a * pitch)

        now = time.perf_counter()
        if not self._pitch_calibrated:
            if self._stable_face_frames < self._STABLE_FACE_MIN:
                self._pitch_calib_start = None
                self._pitch_calib_samples = []
                self._cached_pitch_delta = 0.0
                return 0.0
            if self._pitch_calib_start is None:
                self._pitch_calib_start = now
            self._pitch_calib_samples.append(self._pitch_smooth)
            elapsed = now - self._pitch_calib_start
            if elapsed >= self.config.head_pose_calib_seconds:
                samples = self._pitch_calib_samples
                self._pitch_baseline = float(np.median(samples))
                self._pitch_calibrated = True
                # Reinicia medicao de FPS apos a calibracao.
                self._fps_smoothed = 0.0
                self._fps_clock_ready = False
                print(
                    f"[HEAD POSE] Baseline calibrado: {self._pitch_baseline:.1f} "
                    f"(n={len(samples)}, limiar delta="
                    f"{self.config.head_pitch_down_thresh:.1f})"
                )
            self._cached_pitch_delta = 0.0
            return 0.0

        delta = self._pitch_smooth - self._pitch_baseline
        # Adaptacao lenta so no neutro, para acompanhar mudanca de postura
        # sem "comer" o sinal de cabeca baixa.
        in_head_down = self.head_down_start is not None
        if (
            not in_head_down
            and abs(delta) < self.config.pitch_baseline_idle_band
        ):
            b = self.config.pitch_baseline_alpha
            self._pitch_baseline = (
                ((1.0 - b) * self._pitch_baseline) + (b * self._pitch_smooth)
            )
            delta = self._pitch_smooth - self._pitch_baseline

        self._cached_pitch_delta = delta
        return delta

    def _handle_head_down(self, frame) -> bool:
        """Regra de cabeca baixa: delta de pitch acima do limiar por tempo.

        Usa `_cached_pitch_delta` (ja atualizado no frame). O alerta usa dP,
        nao PITCH absoluto.
        """
        delta = self._cached_pitch_delta
        if delta is None:
            self.head_down_start = None
            self.head_down_alert_sent = False
            return False

        if not self._pitch_calibrated:
            if self._stable_face_frames < self._STABLE_FACE_MIN:
                calib_msg = "CALIBRANDO... mantenha o rosto visivel e estavel"
            else:
                calib_msg = "CALIBRANDO HEAD POSE... postura neutra"
            cv2.putText(
                frame,
                calib_msg,
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                2,
            )
            cv2.putText(
                frame,
                "(r = recalibrar | m = metricas)",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 200, 255),
                1,
            )
            return False

        enter_thresh = self.config.head_pitch_down_thresh
        exit_thresh = enter_thresh - self.config.head_down_release_margin

        if self.head_down_start is None:
            is_down = delta > enter_thresh
        else:
            # Histerese: mantem estado ate cair claramente abaixo do limiar.
            is_down = delta > exit_thresh

        if is_down:
            if self.head_down_start is None:
                self.head_down_start = time.perf_counter()

            down_time = time.perf_counter() - self.head_down_start
            # Mostra progresso do timer para facilitar calibracao manual.
            if down_time < self.config.head_down_seconds:
                cv2.putText(
                    frame,
                    f"Cabeca baixa... {down_time:.1f}/{self.config.head_down_seconds:.1f}s",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 165, 255),
                    2,
                )

            if down_time >= self.config.head_down_seconds:
                cv2.putText(
                    frame,
                    "ALERTA: CABECA BAIXA!",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

                if not self.head_down_alert_sent:
                    self.head_down_events += 1
                    self.head_down_alert_sent = True
                    self.alerts.trigger_async(
                        "Cabeca inclinada. Sinais de sonolencia detectados."
                    )
                    return True
        else:
            self.head_down_start = None
            self.head_down_alert_sent = False
        return False

    def _face_status_text(self) -> str:
        """Texto de status para o overlay sempre visivel."""
        if self._cached_ear is None:
            return "Sem rosto detectado"
        if not self._pitch_calibrated:
            if self._stable_face_frames < self._STABLE_FACE_MIN:
                return "Rosto detectado - estabilizando..."
            return "Calibrando head pose..."
        return "Rosto OK"

    def _draw_status_overlay(self, frame) -> None:
        """HUD minimo todo frame: status, modo e contagens de eventos."""
        mode = "simples" if self.config.simple_face_loop else "avancado"
        detector = "Haar" if self.config.use_haar_detector else "HOG"
        status = self._face_status_text()

        cv2.putText(
            frame,
            f"[{mode}/{detector}] {status}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

        if self.config.debug_frame:
            cv2.putText(
                frame,
                f"Rects: {self._last_rect_count}",
                (10, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
            )

        cv2.putText(
            frame,
            f"Eventos sonolencia: {self.drowsy_events}",
            (15, frame.shape[0] - 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Eventos bocejo: {self.yawn_events}",
            (15, frame.shape[0] - 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            frame,
            f"Eventos cabeca baixa: {self.head_down_events}",
            (15, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 0, 0),
            2,
        )

    def _draw_hud(
        self,
        frame,
        rect,
        ear: float,
        mar: float,
        pitch: Optional[float],
        yaw: Optional[float],
        roll: Optional[float],
        fps: float,
    ) -> None:
        """Desenha caixa no rosto e metricas no video.

        Alertas usam EAR, MAR e dP (delta de pitch). PITCH absoluto,
        YAW e ROLL sao telemetria de referencia.
        """
        if rect is not None:
            cv2.rectangle(
                frame,
                (rect.left(), rect.top()),
                (rect.right(), rect.bottom()),
                (255, 180, 0),
                1,
            )

        if self._show_metrics:
            metrics_x = max(10, int(frame.shape[1] * 0.52))
            cv2.putText(
                frame,
                f"EAR: {ear:.3f}  (lim:{self._ear_thresholds()[0]:.3f})",
                (metrics_x, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
            mar_delta = self._cached_mar_delta
            mar_delta_txt = (
                f"{mar_delta:+.3f}" if mar_delta is not None else "--"
            )
            cv2.putText(
                frame,
                f"MAR: {mar:.3f}  (dM:{mar_delta_txt})",
                (metrics_x, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
            pitch_txt = f"{pitch:.1f}" if pitch is not None else "--"
            delta = self._cached_pitch_delta
            delta_txt = f"{delta:.1f}" if delta is not None else "--"
            yaw_txt = f"{yaw:.1f}" if yaw is not None else "--"
            roll_txt = f"{roll:.1f}" if roll is not None else "--"
            cv2.putText(
                frame,
                f"dP: {delta_txt}  (P:{pitch_txt})",
                (metrics_x, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                f"YAW: {yaw_txt}  ROLL: {roll_txt}",
                (metrics_x, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}" if fps > 0 else "FPS: --",
                (metrics_x, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )

    def _clear_detection_cache(self) -> None:
        """Limpa cache e estados de alerta apos perda prolongada do rosto.

        Mantem o baseline ja calibrado para nao recalibrar a cada perda curta.
        Preserva o timer de sonolencia se um episodio estava em andamento.
        """
        preserve_eye_timer = self.eye_closed_start is not None
        saved_eye_closed_start = self.eye_closed_start
        saved_eye_closed_paused_total = self._eye_closed_paused_total
        saved_eye_closed_pause_begin = self._eye_closed_pause_begin
        saved_drowsy_alert_sent = self.drowsy_alert_sent

        self._cached_rect = None
        self._smoothed_rect = None
        self._smoothed_pred_rect = None
        self._force_face_detect = False
        self._pose_freeze_start = None
        self._cached_ear = None
        self._cached_mar = None
        self._cached_mar_delta = None
        self._cached_pitch = None
        self._cached_yaw = None
        self._cached_roll = None
        self._cached_pitch_delta = None
        self._ear_smooth = None
        self._mar_smooth = None
        self._pitch_smooth = None
        self._cached_rvec = None
        self._cached_tvec = None
        self._cached_camera_matrix = None
        self._cached_shape = None
        self._cached_left_eye = None
        self._cached_right_eye = None
        self._reset_overlay_state()
        self._frames_since_face_detect = 0
        self._stable_face_frames = 0
        if preserve_eye_timer:
            self.eye_closed_start = saved_eye_closed_start
            self._eye_closed_paused_total = saved_eye_closed_paused_total
            self._eye_closed_pause_begin = saved_eye_closed_pause_begin
            self.drowsy_alert_sent = saved_drowsy_alert_sent
        else:
            self.eye_closed_start = None
            self._eye_closed_paused_total = 0.0
            self._eye_closed_pause_begin = None
            self.drowsy_alert_sent = False
        self._ear_head_suppressed = False
        self.yawn_active = False
        self.yawn_open_start = None
        self.head_down_start = None
        self.head_down_alert_sent = False

    def _resize_frame(self, frame):
        """Redimensiona pela largura configurada com INTER_AREA (mais barato)."""
        height, width = frame.shape[:2]
        target_w = self.config.frame_width
        if width == target_w:
            return frame
        target_h = max(1, int(height * (target_w / float(width))))
        return cv2.resize(
            frame,
            (target_w, target_h),
            interpolation=cv2.INTER_AREA,
        )

    def _draw_debug_frame_overlay(self, frame, video_stream) -> None:
        """Mostra CAP -> PROC por 5s para diagnosticar resolucao instavel."""
        if not self.config.debug_frame or self._run_start_time is None:
            return
        if (time.perf_counter() - self._run_start_time) > 5.0:
            return

        raw_h, raw_w = video_stream.last_raw_shape
        proc_h, proc_w = frame.shape[:2]
        cv2.putText(
            frame,
            f"CAP: {raw_w}x{raw_h} -> PROC: {proc_w}x{proc_h}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )

    def run(self) -> None:
        """Executa monitoramento em tempo real."""
        cv2.setUseOptimized(True)
        print("[INFO] Iniciando stream da camera (libcamera)...")
        detector_name = "Haar" if self.config.use_haar_detector else "HOG"
        # O Haar e o gargalo do frame e e paralelizavel. Se o OpenCV
        # estiver limitado a 1 thread, da para ganhar bastante sem mudar
        # nada no que e detectado.
        threads_antes = cv2.getNumThreads()
        nucleos = os.cpu_count() or 1
        if threads_antes < nucleos:
            cv2.setNumThreads(nucleos)
        print(
            f"[INFO] OpenCV threads: {threads_antes} -> "
            f"{cv2.getNumThreads()} ({nucleos} nucleos)"
        )
        if self.config.simple_face_loop:
            print(
                f"[INFO] Modo simples: {detector_name} todo frame, "
                f"gray {'CLAHE' if self.config.use_clahe else 'cru'}, "
                f"predictor {'CLAHE' if self.config.predictor_clahe else 'cru'}, "
                f"largura {self.config.frame_width}px"
            )
        else:
            print(
                f"[INFO] Modo avancado: {detector_name}, "
                f"stride {self.config.face_detect_stride}, "
                f"CLAHE={'sim' if self.config.use_clahe else 'nao'}"
            )
        video_stream = LibcameraStream(
            width=self.config.camera_capture_width,
            height=self.config.camera_capture_height,
            fps=self.config.camera_capture_fps,
            webcam_fallback=self.config.webcam,
            flip_horizontal=self.config.camera_flip_h,
            rotate_degrees=self.config.camera_rotate,
        ).start()
        time.sleep(1.0)
        print("[INFO] Aquecendo camera (15 frames)...")
        for _ in range(15):
            video_stream.read()
        if not self.config.headless:
            cv2.namedWindow(self.config.window_title, cv2.WINDOW_AUTOSIZE)
        self._run_start_time = time.perf_counter()
        previous_frame_time = time.perf_counter()

        try:
            profile = self.config.profile
            while True:
                # 1) Captura frame atual.
                stage_t = time.perf_counter()
                frame = video_stream.read()
                if frame is None:
                    print("[WARN] Frame invalido recebido da camera.")
                    continue
                if profile:
                    stage_t = self._profile_mark("captura", stage_t)

                current_frame_time = time.perf_counter()
                # FPS so conta apos calibracao do head pose (evita pico no grafico).
                if self._pitch_calibrated:
                    if not self._fps_clock_ready:
                        self._fps_clock_ready = True
                        self._fps_smoothed = 0.0
                    else:
                        elapsed_time = current_frame_time - previous_frame_time
                        fps = (1.0 / elapsed_time) if elapsed_time > 0 else 0.0
                        if self._fps_smoothed == 0.0:
                            self._fps_smoothed = fps
                        else:
                            self._fps_smoothed = (
                                (self._fps_smoothed * 0.9) + (fps * 0.1)
                            )
                    previous_frame_time = current_frame_time
                else:
                    previous_frame_time = current_frame_time
                    self._fps_smoothed = 0.0
                    self._fps_clock_ready = False

                # 2) Padroniza tamanho e converte para escala de cinza.
                frame = self._resize_frame(frame)
                proc_shape = frame.shape[:2]
                if (
                    self._last_frame_shape is not None
                    and proc_shape != self._last_frame_shape
                ):
                    self._clear_detection_cache()
                self._last_frame_shape = proc_shape
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if profile:
                    stage_t = self._profile_mark("preparo", stage_t)

                self._frame_index += 1
                should_process = (
                    self._frame_index % self.config.processing_stride == 0
                )

                # 3) Landmarks/metricas a cada processing_stride.
                if should_process:
                    if self.config.simple_face_loop:
                        self._process_simple_detection(
                            frame, gray, current_frame_time
                        )
                    else:
                        self._process_advanced_detection(
                            frame, gray, current_frame_time
                        )
                if profile:
                    stage_t = self._profile_mark("deteccao", stage_t)

                # Em frames sem processamento pesado, reaproveita landmarks recentes
                # para evitar "piscar" visual.
                if (
                    not should_process
                    and self._cached_shape is not None
                    and self._cached_left_eye is not None
                    and self._cached_right_eye is not None
                ):
                    self._draw_landmarks(
                        frame,
                        self._cached_left_eye,
                        self._cached_right_eye,
                        self._cached_shape,
                    )

                if (
                    self._cached_ear is not None
                    and self._cached_mar is not None
                ):
                    fps_for_audit = (
                        self._fps_smoothed
                        if (
                            self._pitch_calibrated
                            and self._fps_clock_ready
                            and self._fps_smoothed > 0
                        )
                        else float("nan")
                    )
                    self.audit.record_metrics(
                        timestamp=current_frame_time,
                        ear=self._cached_ear,
                        mar=self._cached_mar,
                        pitch=self._cached_pitch,
                        yaw=self._cached_yaw,
                        roll=self._cached_roll,
                        pitch_delta=self._cached_pitch_delta,
                        fps=fps_for_audit,
                        drowsy_events=self.drowsy_events,
                        yawn_events=self.yawn_events,
                        head_down_events=self.head_down_events,
                    )
                    self._draw_hud(
                        frame,
                        self._cached_rect,
                        self._cached_ear,
                        self._cached_mar,
                        self._cached_pitch,
                        self._cached_yaw,
                        self._cached_roll,
                        self._fps_smoothed,
                    )

                # 6) Mostra frame na tela e verifica tecla de saida.
                self.audit.add_frame(current_frame_time, frame)
                self.audit.process_pending_event_clips(current_frame_time)
                self._draw_debug_frame_overlay(frame, video_stream)
                self._draw_status_overlay(frame)
                if profile:
                    stage_t = self._profile_mark("auditoria", stage_t)
                if not self.config.headless:
                    self._setup_display_window(frame)
                    cv2.imshow(self.config.window_title, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord("r"):
                        self._reset_calibration()
                    if key == ord("m"):
                        self._show_metrics = not self._show_metrics
                if profile:
                    self._profile_mark("tela", stage_t)
                    self._profile_frames += 1
                    self._profile_report()
        finally:
            try:
                video_stream.stop()
            except Exception:
                pass
            try:
                if not self.config.headless:
                    cv2.destroyAllWindows()
                    cv2.waitKey(1)
            except Exception:
                pass
            try:
                audit_result = self.audit.finalize(
                    ear_thresh=self._ear_thresholds()[0],
                    mar_thresh=self._effective_mar_thresh(),
                    pitch_thresh=self.config.head_pitch_down_thresh,
                )
                if audit_result.get("enabled"):
                    print(
                        f"[AUDITORIA] Relatorio: {audit_result.get('report')} | "
                        f"CSV: {audit_result.get('metrics_csv')} | "
                        f"Clips: {len(audit_result.get('clips', []))}"
                    )
            except OSError as exc:
                print(f"[AUDITORIA] Falha ao salvar artefatos: {exc}")
            except Exception as exc:
                print(f"[AUDITORIA] Falha ao salvar artefatos: {exc}")
            print("[INFO] Encerrado com sucesso.")
