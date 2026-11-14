"""Loop principal de processamento de video e regras de negocio.

Fluxo geral por frame:
1) captura imagem da webcam;
2) detecta rosto e landmarks;
3) calcula metricas (EAR/MAR/Head Pose);
4) aplica regras de sonolencia, bocejo e cabeca baixa;
5) desenha informacoes na tela.
"""

from typing import Optional
import time
import cv2
import numpy as np
from imutils import face_utils
from imutils.video import VideoStream

from alerts import AlertManager
from audit import AuditManager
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
        # Abertura normal medida na calibracao. None = ainda nao medida.
        self._ear_baseline: Optional[float] = None
        self._ear_calibrated = False
        self._ear_calib_samples: list = []
        self._ear_calib_start: Optional[float] = None
        # EMA do MAR (evita reset do timer de bocejo por 1 frame ruidoso).
        self._mar_smooth: Optional[float] = None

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
        # FPS so e medido apos a calibracao do head pose (evita pico no grafico).
        self._fps_clock_ready = False

        # Cache do ultimo resultado para reduzir trabalho por frame.
        self._cached_rect = None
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
        # Overlay visual (so desenho; nao entra em EAR/MAR/dP).
        self._overlay_left_eye = None
        self._overlay_right_eye = None
        self._overlay_mouth = None
        self._overlay_rvec = None
        self._overlay_tvec = None
        self._overlay_smooth_alpha = 0.20
        # Medicao de tempo por etapa (so com --profile).
        self._profile_acc: dict = {}
        self._profile_frames = 0
        self._profile_last_report = 0.0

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

    def _reset_calibration(self) -> None:
        """Recalibra cabeca e abertura normal do olho (tecla r).

        O bocejo continua no limiar fixo. Tempo, contadores, grafico e
        CSV da sessao permanecem.
        """
        self._pitch_calibrated = False
        self._pitch_calib_start = None
        self._pitch_calib_samples = []
        self._pitch_baseline = None
        self._pitch_smooth = None
        self._cached_pitch_delta = None
        self._fps_smoothed = 0.0
        self._fps_clock_ready = False
        self._ear_baseline = None
        self._ear_calibrated = False
        self._ear_calib_samples = []
        self._ear_calib_start = None
        self._ear_smooth = None
        self.eye_closed_start = None
        self._eye_closed_paused_total = 0.0
        self._eye_closed_pause_begin = None
        self.yawn_open_start = None
        self.yawn_last_event_ts = 0.0
        self.head_down_start = None
        self._ear_head_suppressed = False
        # Episodio em andamento no momento do r conta como ja avisado: so
        # volta a alertar depois de abrir o olho, fechar a boca e levantar
        # a cabeca. Sem isso o mesmo episodio virava um alerta novo.
        self.drowsy_alert_sent = True
        self.yawn_active = True
        self.head_down_alert_sent = True
        print(
            "[CALIBRACAO] Recalibrando cabeca e olho. "
            "Sessao mantida "
            f"(sonolencia={self.drowsy_events}, "
            f"bocejo={self.yawn_events}, "
            f"cabeca_baixa={self.head_down_events}). "
            "Olhe para a camera com os olhos na abertura normal."
        )

    def _smooth_overlay_array(self, previous, current):
        """EMA so para desenho. Nao altera as metricas."""
        current_arr = np.asarray(current, dtype=np.float32)
        if previous is None or previous.shape != current_arr.shape:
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

    def _draw_landmarks(self, frame, left_eye, right_eye, shape) -> None:
        """Desenha contornos de referencia para depuracao visual."""
        if not self.config.show_landmarks:
            return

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

    def _ear_thresholds(self) -> tuple:
        """Entrada e saida do olho fechado.

        Padrao: fracao da abertura medida na calibracao. O olho normal
        fica acima da saida, entao o aviso some sem abrir alem do comum.
        --eye-thresh troca isso por um numero fixo.
        """
        if self.config.eye_use_absolute or self._ear_baseline is None:
            enter = self.config.eye_ar_thresh
            return enter, enter + self.config.eye_ar_release_margin
        ratio = self.config.eye_open_ratio_thresh
        enter = self._ear_baseline * ratio
        exit_thresh = self._ear_baseline * (
            ratio + self.config.eye_ratio_release_margin
        )
        return enter, exit_thresh

    def _update_ear_calibration(self, ear: float) -> None:
        """Mede a abertura normal do olho na mesma janela da cabeca.

        Percentil 75: um piscar no meio nao puxa o repouso para baixo.
        """
        if self.config.eye_use_absolute or self._ear_calibrated:
            return
        now = time.perf_counter()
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

    def _handle_drowsiness(
        self, frame, ear: float, ear_raw: Optional[float] = None
    ) -> bool:
        """Regra de sonolencia: EAR baixo por um tempo continuo.

        Entrada e saida vem de _ear_thresholds(). A decisao usa o EAR
        suavizado: um quadro baixo isolado nao segura o aviso na tela.
        Pausada quando dP indica cabeca abaixada (evita falso EAR por angulo).
        Pausada tambem durante a calibracao: ali a pose ainda esta sendo
        definida e a supressao por head pose nem existe, entao um EAR
        baixo viraria alerta sozinho logo apos o r.
        """
        del ear_raw
        if not self._pitch_calibrated:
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
        if self.eye_closed_start is None:
            is_closed = ear < enter_thresh
        else:
            is_closed = ear < exit_thresh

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

    def _handle_yawn(self, frame, mar: float) -> bool:
        """Regra de bocejo por MAR (Mouth Aspect Ratio).

        Entrada: MAR > mar_thresh.
        Saida (histerese): MAR <= mar_thresh - mar_release_margin.
        Precisa manter abertura por yawn_open_seconds + cooldown entre episodios.
        Nao conta durante a calibracao (mesmo motivo da sonolencia).
        """
        if not self._pitch_calibrated:
            return False

        enter_thresh = self.config.mar_thresh
        exit_thresh = enter_thresh - self.config.mar_release_margin

        if self.yawn_open_start is None:
            is_yawning = mar > enter_thresh
        else:
            is_yawning = mar > exit_thresh

        if not is_yawning:
            self.yawn_active = False
            self.yawn_open_start = None
            return False

        now = time.perf_counter()
        if self.yawn_open_start is None:
            self.yawn_open_start = now

        open_time = now - self.yawn_open_start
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

    def _update_pitch_calibration(self, pitch: Optional[float]) -> Optional[float]:
        """Suaviza pitch e calibra baseline da postura natural.

        Fase 1: coleta amostras olhando para a camera (calib_seconds).
        Fase 2: delta = pitch_suave - baseline; baseline so se adapta
        quando o usuario esta perto do neutro (nao absorve o ninar).
        """
        if pitch is None:
            self._cached_pitch_delta = None
            return None

        if self._pitch_smooth is None:
            self._pitch_smooth = pitch
        else:
            a = self.config.pitch_smooth_alpha
            self._pitch_smooth = ((1.0 - a) * self._pitch_smooth) + (a * pitch)

        now = time.perf_counter()
        if not self._pitch_calibrated:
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
            cv2.putText(
                frame,
                "CALIBRANDO... olhos na abertura normal",
                (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 200, 255),
                2,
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

        if self.config.show_metrics_overlay:
            cv2.putText(
                frame,
                f"EAR: {ear:.3f}",
                (430, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                f"MAR: {mar:.3f}",
                (430, 50),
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
            # dP e o sinal do alerta de cabeca baixa (pitch absoluto e so referencia).
            cv2.putText(
                frame,
                f"dP: {delta_txt}  (P:{pitch_txt})",
                (380, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                f"YAW: {yaw_txt}  ROLL: {roll_txt}",
                (400, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                2,
            )
            cv2.putText(
                frame,
                f"FPS: {fps:.1f}" if fps > 0 else "FPS: --",
                (430, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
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
        self._cached_ear = None
        self._cached_mar = None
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
        self._overlay_left_eye = None
        self._overlay_right_eye = None
        self._overlay_mouth = None
        self._overlay_rvec = None
        self._overlay_tvec = None
        self._frames_since_face_detect = 0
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

    def run(self) -> None:
        """Executa monitoramento em tempo real."""
        cv2.setUseOptimized(True)
        print("[INFO] Iniciando stream da webcam...")
        video_stream = VideoStream(src=self.config.webcam).start()
        # Reduz fila da camera quando a API permitir (menos atraso).
        capture = getattr(video_stream, "stream", None)
        if capture is not None:
            try:
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
        # --- OPCOES PARA CAMERA CSI (cabo flat) NO RASPBERRY PI ---
        # Mantido em comentario para NAO alterar o comportamento atual.
        # 1) OpenCV + GStreamer (libcamera) [RECOMENDADO]:
        # csi_pipeline = (
        #     "libcamerasrc ! "
        #     "video/x-raw,width=640,height=480,framerate=30/1 ! "
        #     "videoconvert ! appsink drop=true max-buffers=1"
        # )
        # cap = cv2.VideoCapture(csi_pipeline, cv2.CAP_GSTREAMER)
        # if not cap.isOpened():
        #     raise RuntimeError("Falha ao abrir camera CSI via GStreamer/libcamera.")
        #
        # [TROCA DE LEITURA NO LOOP]
        # success, frame = cap.read()
        # if not success:
        #     frame = None
        #
        # 2) OpenCV + /dev/video0 (quando camera CSI estiver exposta via v4l2):
        # cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
        # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        # success, frame = cap.read()
        # if not success:
        #     frame = None
        time.sleep(1.0)
        previous_frame_time = time.perf_counter()

        try:
            profile = self.config.profile
            while True:
                # 1) Captura frame atual.
                stage_t = time.perf_counter() if profile else 0.0
                frame = video_stream.read()
                # Para CSI/libcamera (quando ativar o bloco acima), substituir por:
                # success, frame = cap.read()
                # if not success:
                #     frame = None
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
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if profile:
                    stage_t = self._profile_mark("preparo", stage_t)

                self._frame_index += 1
                should_process = (
                    self._frame_index % self.config.processing_stride == 0
                )

                # 3) Landmarks/metricas a cada processing_stride;
                #    HOG so a cada face_detect_stride (reusa bbox nos demais).
                if should_process:
                    self._frames_since_face_detect += 1
                    should_detect = (
                        self._cached_rect is None
                        or self._missed_detections > 0
                        or (
                            self._frames_since_face_detect
                            >= self.config.face_detect_stride
                        )
                    )

                    rect = None
                    if should_detect:
                        rects = self.detector.detect_faces(gray)
                        self._frames_since_face_detect = 0
                        if rects:
                            rect = rects[0]
                        elif self._cached_rect is not None:
                            rect = FaceLandmarkDetector.expand_and_clamp_rect(
                                self._cached_rect,
                                gray.shape,
                                pad_ratio=0.0,
                            )
                    elif self._cached_rect is not None:
                        # Bbox ja veio dos landmarks do frame anterior (sem expandir 8%).
                        rect = FaceLandmarkDetector.expand_and_clamp_rect(
                            self._cached_rect,
                            gray.shape,
                            pad_ratio=0.0,
                        )

                    if rect is not None:
                        shape = self.detector.predictor(gray, rect)
                        shape = face_utils.shape_to_np(shape)

                        # 4) Calcula metricas faciais do rosto atual.
                        ear_raw, left_eye, right_eye = self._extract_ear(shape)
                        if self._ear_smooth is None:
                            self._ear_smooth = ear_raw
                        else:
                            a = self.config.ear_smooth_alpha
                            self._ear_smooth = (
                                ((1.0 - a) * self._ear_smooth) + (a * ear_raw)
                            )
                        ear = self._ear_smooth
                        mar = mouth_aspect_ratio(shape)
                        if self._mar_smooth is None:
                            self._mar_smooth = mar
                        else:
                            a = self.config.mar_smooth_alpha
                            self._mar_smooth = (
                                ((1.0 - a) * self._mar_smooth) + (a * mar)
                            )
                        mar = self._mar_smooth
                        pose = estimate_head_pose(shape, frame.shape)

                        # Atualiza caixa a partir dos pontos: acompanha o rosto
                        # entre rodadas do HOG e evita boca "no queixo".
                        self._cached_rect = FaceLandmarkDetector.rect_from_shape(
                            shape,
                            gray.shape,
                            pad_ratio=0.03,
                        )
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

                        # 5) Atualiza visual e regras de alerta.
                        self._draw_landmarks(frame, left_eye, right_eye, shape)
                        self._update_ear_calibration(ear)
                        self._update_pitch_calibration(self._cached_pitch)
                        drowsy_event_triggered = self._handle_drowsiness(
                            frame, ear, ear_raw
                        )
                        if drowsy_event_triggered:
                            self.audit.register_event(
                                event_type="sonolencia",
                                event_ts=current_frame_time,
                                fps_hint=self._fps_smoothed,
                            )
                        yawn_event_triggered = self._handle_yawn(frame, mar)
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
                    else:
                        self._missed_detections += 1
                        # Pequena tolerancia evita "piscar" em perdas curtas de deteccao.
                        if self._missed_detections > self._max_missed_detections:
                            self._clear_detection_cache()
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
                saved_clips = self.audit.process_pending_event_clips(current_frame_time)
                for clip_path in saved_clips:
                    print(f"[AUDITORIA] Clip salvo: {clip_path}")
                if profile:
                    stage_t = self._profile_mark("auditoria", stage_t)
                cv2.imshow(self.config.window_title, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    self._reset_calibration()
                if profile:
                    self._profile_mark("tela", stage_t)
                    self._profile_frames += 1
                    self._profile_report()
        finally:
            try:
                ear_enter, _ear_exit = self._ear_thresholds()
                audit_result = self.audit.finalize(
                    ear_thresh=ear_enter,
                    mar_thresh=self.config.mar_thresh,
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
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
            try:
                video_stream.stop()
            except Exception:
                pass
            print("[INFO] Encerrado com sucesso.")
