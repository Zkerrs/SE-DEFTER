"""Recursos de auditoria para eventos detectados no monitor.

Este modulo centraliza:
1) buffer circular de frames recentes;
2) export de clipes pre e pos-evento (ex.: bocejo);
3) registro de series temporais para analise;
4) geracao de relatorio e graficos para apresentacao.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
import csv
import io
import os
import shutil
import subprocess
import time
import wave
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import AuditConfig


class AuditManager:
    """Gerencia evidencias de auditoria e artefatos de apresentacao."""

    def __init__(self, cfg: AuditConfig) -> None:
        self.cfg = cfg
        self._output_dir = os.path.abspath(cfg.output_dir)
        self._frame_buffer: Deque[Tuple[float, bytes]] = deque()
        self._metrics: List[Dict[str, float]] = []
        self._event_clip_count = 0
        self._clip_paths: List[str] = []
        self._pending_events: List[Dict[str, object]] = []
        self._clip_futures: List[Tuple[str, Future]] = []
        self._writer_pool: Optional[ThreadPoolExecutor] = None
        self._audit_frame_index = 0
        self._last_exported_end_ts = None
        self._open_clip = None
        self._last_register_key = None
        self._last_accept_ts: Dict[str, float] = {}
        self._last_queued_key = None
        self._log_t0: Optional[float] = None
        self._session_alerts: List[Dict[str, object]] = []
        self._session_clips: List[Dict[str, object]] = []

        self._clips_dir = os.path.join(self._output_dir, "clips")
        self._charts_dir = os.path.join(self._output_dir, "graficos")

        if self.cfg.enabled:
            os.makedirs(self._clips_dir, exist_ok=True)
            os.makedirs(self._charts_dir, exist_ok=True)
            # Escrita de video em thread dedicada evita travar o loop da webcam.
            self._writer_pool = ThreadPoolExecutor(max_workers=1)

    def add_frame(self, timestamp: float, frame: np.ndarray) -> None:
        """Guarda frame comprimido no buffer temporal (amostrado)."""
        if not self.cfg.enabled:
            return

        self._audit_frame_index += 1
        if self._audit_frame_index % max(1, self.cfg.frame_stride) != 0:
            return

        frame_to_store = frame
        max_w = int(self.cfg.max_frame_width)
        if max_w > 0 and frame.shape[1] > max_w:
            height, width = frame.shape[:2]
            new_h = max(1, int(height * (max_w / float(width))))
            frame_to_store = cv2.resize(
                frame,
                (max_w, new_h),
                interpolation=cv2.INTER_AREA,
            )

        ok, encoded = cv2.imencode(
            ".jpg",
            frame_to_store,
            [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg.jpeg_quality)],
        )
        if not ok:
            return

        self._frame_buffer.append((timestamp, encoded.tobytes()))
        self._trim_old_frames(timestamp)

    def _trim_old_frames(self, current_ts: float) -> None:
        retain_window = float(self.cfg.pre_event_seconds + self.cfg.post_event_seconds + 2)
        min_ts = current_ts - retain_window
        # Nao apaga o comeco de um clipe ainda aberto (pode estar esticando).
        open_clip = getattr(self, "_open_clip", None)
        if open_clip is not None:
            first_start = float(open_clip["event_ts"]) - float(
                self.cfg.pre_event_seconds
            )
            min_ts = min(min_ts, first_start)
        while self._frame_buffer and self._frame_buffer[0][0] < min_ts:
            self._frame_buffer.popleft()

    def record_metrics(
        self,
        timestamp: float,
        ear: float,
        mar: float,
        fps: float,
        drowsy_events: int,
        yawn_events: int,
        pitch: Optional[float] = None,
        yaw: Optional[float] = None,
        roll: Optional[float] = None,
        pitch_delta: Optional[float] = None,
        head_down_events: int = 0,
    ) -> None:
        """Registra serie temporal de metricas para analise."""
        if not self.cfg.enabled:
            return

        self._metrics.append(
            {
                "timestamp": timestamp,
                "ear": ear,
                "mar": mar,
                "pitch": float(pitch) if pitch is not None else float("nan"),
                "yaw": float(yaw) if yaw is not None else float("nan"),
                "roll": float(roll) if roll is not None else float("nan"),
                "pitch_delta": (
                    float(pitch_delta) if pitch_delta is not None else float("nan")
                ),
                "fps": fps,
                "drowsy_events": float(drowsy_events),
                "yawn_events": float(yawn_events),
                "head_down_events": float(head_down_events),
            }
        )

    def reset_session(self) -> None:
        """Zera serie temporal e eventos pendentes.

        A tecla r nao chama isto: a recalibracao mantem tempo, alertas
        e grafico. Clips ja gravados no disco permanecem.
        """
        self._metrics = []
        self._pending_events = []
        self._frame_buffer.clear()
        self._audit_frame_index = 0
        self._last_exported_end_ts = None
        self._open_clip = None
        self._last_register_key = None
        self._last_accept_ts = {}
        self._last_queued_key = None
        self._log_t0 = None
        self._session_alerts = []
        self._session_clips = []

    def _clip_label(self, types) -> str:
        """Um tipo = nome do alerta; mais de um tipo = completo."""
        if len(types) > 1:
            return "completo"
        return str(next(iter(types))) if types else "evento"

    def register_event(
        self,
        event_type: str,
        event_ts: float,
        fps_hint: float,
    ) -> None:
        """Agenda clipe, fundindo tudo que cair nos 6 s apos o ultimo alerta.

        - dois bocejos perto: um arquivo bocejo_*.mp4
        - bocejo + cabeca baixa / sonolencia perto: um arquivo completo_*.mp4
        - espera > 6 s: clipe novo
        """
        if not self.cfg.enabled:
            return
        event_ts = float(event_ts)
        # Mesmo frame, dois caminhos de deteccao.
        same_frame = (event_type, round(event_ts, 3))
        if self._last_register_key == same_frame:
            return
        self._last_register_key = same_frame

        # O contador da tela ja subiu. Grafico e log marcam este alerta
        # sempre: os filtros abaixo so evitam um clipe repetido.
        self._note_alert(event_type, event_ts)

        # O alerta as vezes dispara de novo em seguida (perda curta do
        # rosto zera a flag). O cooldown real entre bocejos e 3 s, entao
        # menos que isso nao abre outro arquivo de video.
        last_same = self._last_accept_ts.get(event_type)
        if last_same is not None and (event_ts - last_same) < 2.5:
            return

        # Video acabou de fechar: o resto daquele episodio nao vira outro arquivo.
        last_end = self._last_exported_end_ts
        if last_end is not None and event_ts <= float(last_end) + 1.0:
            return

        self._last_accept_ts[event_type] = event_ts

        post = float(self.cfg.post_event_seconds)
        open_clip = self._open_clip
        if open_clip is not None and event_ts <= float(open_clip["end_ts"]):
            open_clip["event_types"].add(event_type)
            open_clip["alert_timestamps"].append(event_ts)
            open_clip["end_ts"] = event_ts + post
            if fps_hint and fps_hint > 0:
                open_clip["fps_hint"] = fps_hint
            return

        self._open_clip = {
            "event_types": {event_type},
            "event_ts": event_ts,
            "alert_timestamps": [event_ts],
            "end_ts": event_ts + post,
            "fps_hint": fps_hint,
        }

    def process_pending_event_clips(
        self,
        current_ts: float,
        force: bool = False,
    ) -> List[str]:
        """Fecha o clipe aberto so depois da janela do ultimo alerta."""
        if not self.cfg.enabled:
            return self._collect_finished_clips(wait=False)

        open_clip = getattr(self, "_open_clip", None)
        if open_clip is not None:
            should_save = force or (current_ts >= float(open_clip["end_ts"]))
            if should_save:
                types = set(open_clip["event_types"])
                clip_end = (
                    min(current_ts, open_clip["end_ts"])
                    if force
                    else open_clip["end_ts"]
                )
                self._last_exported_end_ts = float(clip_end)
                self._open_clip = None
                self._queue_event_clip_window(
                    event_type=self._clip_label(types),
                    event_types=types,
                    event_ts=open_clip["event_ts"],
                    end_ts=clip_end,
                    fps_hint=open_clip["fps_hint"],
                    alert_timestamps=list(open_clip.get("alert_timestamps") or []),
                )

        return self._collect_finished_clips(wait=False)

    def _queue_event_clip_window(
        self,
        event_type: str,
        event_ts: float,
        end_ts: float,
        fps_hint: float,
        event_types=None,
        alert_timestamps=None,
    ) -> None:
        """Exporta clipe da janela [primeiro alerta - pre, ultimo + post]."""
        if (
            not self.cfg.enabled
            or not self._frame_buffer
            or self._writer_pool is None
        ):
            return

        start_ts = event_ts - float(self.cfg.pre_event_seconds)
        selected = [
            (ts, jpeg_bytes)
            for ts, jpeg_bytes in self._frame_buffer
            if start_ts <= ts <= end_ts
        ]
        if not selected:
            return

        queued_key = (round(float(event_ts), 1), event_type)
        if queued_key == self._last_queued_key:
            return
        self._last_queued_key = queued_key

        self._event_clip_count += 1
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_event_type = "".join(
            ch for ch in event_type.lower() if ch.isalnum() or ch in ("_", "-")
        ) or "evento"
        clip_name = f"{safe_event_type}_{stamp}_{self._event_clip_count:03d}.mp4"
        clip_path = os.path.join(self._clips_dir, clip_name)

        # FPS pelo tempo real dos frames: evita video acelerado quando
        # frame_stride > 1 (antes usava o FPS do monitor e o MP4 "corria").
        writer_fps = self._clip_fps_from_timestamps(
            [ts for ts, _ in selected],
            fps_hint=fps_hint,
        )
        clip_t0 = float(selected[0][0])
        alerts = alert_timestamps or [event_ts]
        beep_offsets = [
            max(0.0, float(t) - clip_t0)
            for t in alerts
            if clip_t0 <= float(t) <= float(selected[-1][0]) + 0.05
        ]
        future = self._writer_pool.submit(
            self._write_clip_job,
            clip_path,
            selected,
            writer_fps,
            beep_offsets,
        )
        self._clip_futures.append((clip_path, future))
        tipos = event_types or {event_type}
        tipos_txt = " + ".join(sorted(str(t) for t in tipos))
        self._session_clips.append(
            {
                "arquivo": clip_name,
                "rotulo": event_type,
                "tipos": sorted(str(t) for t in tipos),
            }
        )
        duracao = selected[-1][0] - selected[0][0] if len(selected) > 1 else 0.0
        print(
            f"[CLIP] Video gerado: {clip_name}  ({tipos_txt})  "
            f"{len(selected)} frames  {writer_fps:.1f} fps  "
            f"~{duracao:.1f}s  beeps={len(beep_offsets)}"
        )
        self._save_session_log(announce=False)

    @staticmethod
    def _clip_fps_from_timestamps(
        timestamps: List[float],
        fps_hint: float = 0.0,
    ) -> float:
        """FPS que faz o MP4 durar o mesmo tempo da cena real."""
        if len(timestamps) >= 2:
            span = float(timestamps[-1]) - float(timestamps[0])
            if span > 0.05:
                fps = (len(timestamps) - 1) / span
                return float(max(4.0, min(30.0, fps)))
        if fps_hint and fps_hint > 0:
            return float(max(4.0, min(30.0, fps_hint)))
        return 10.0

    @staticmethod
    def _write_clip_job(
        clip_path: str,
        selected: List[Tuple[float, bytes]],
        writer_fps: float,
        beep_offsets: Optional[List[float]] = None,
    ) -> None:
        """Grava MP4 e, se houver ffmpeg, embute beep em cada alerta."""
        if not selected:
            return
        first_frame = AuditManager._decode_jpeg(selected[0][1])
        if first_frame is None:
            return

        h, w = first_frame.shape[:2]
        beeps = list(beep_offsets or [])
        silent_path = clip_path + ".silent.mp4"
        wav_path = clip_path + ".beep.wav"
        writer = cv2.VideoWriter(
            silent_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            writer_fps,
            (w, h),
        )

        try:
            for _ts, jpeg_bytes in selected:
                frame = AuditManager._decode_jpeg(jpeg_bytes)
                if frame is None:
                    continue
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(
                        frame, (w, h), interpolation=cv2.INTER_LINEAR
                    )
                # O frame ja traz o aviso do monitor dizendo qual e o
                # alerta; aqui o instante e marcado so pelo beep.
                writer.write(frame)
        finally:
            writer.release()

        duration = (
            (len(selected) - 1) / writer_fps if writer_fps > 0 else 1.0
        )
        duration = max(duration, 0.2)
        try:
            AuditManager._write_beep_wav(wav_path, duration, beeps)
            muxed = AuditManager._mux_audio_into_video(
                silent_path, wav_path, clip_path
            )
            if not muxed:
                # Sem ffmpeg: fica o video silencioso, sem o beep.
                shutil.move(silent_path, clip_path)
                print(
                    "[CLIP] ffmpeg nao encontrado: video sem audio. "
                    "Instale com: sudo apt install ffmpeg"
                )
        finally:
            for tmp in (silent_path, wav_path):
                try:
                    if os.path.isfile(tmp):
                        os.remove(tmp)
                except OSError:
                    pass

    @staticmethod
    def _write_beep_wav(
        path: str,
        duration_s: float,
        offsets: List[float],
        sample_rate: int = 22050,
    ) -> None:
        """Gera WAV com silencio + beep curto em cada offset (segundos)."""
        n_samples = max(1, int(round(duration_s * sample_rate)))
        audio = np.zeros(n_samples, dtype=np.float32)
        beep_n = int(0.18 * sample_rate)
        t = np.arange(beep_n, dtype=np.float32) / float(sample_rate)
        tone = 0.55 * np.sin(2.0 * np.pi * 880.0 * t)
        fade = max(1, int(0.015 * sample_rate))
        tone[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        tone[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)

        for offset in offsets:
            start = int(round(float(offset) * sample_rate))
            if start >= n_samples:
                continue
            end = min(n_samples, start + beep_n)
            audio[start:end] += tone[: end - start]

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        with wave.open(path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm.tobytes())

    @staticmethod
    def _mux_audio_into_video(
        video_path: str,
        audio_path: str,
        output_path: str,
    ) -> bool:
        """Junta video + beep em um MP4. Precisa do ffmpeg no PATH."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return False
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            video_path,
            "-i",
            audio_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            output_path,
        ]
        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return result.returncode == 0 and os.path.isfile(output_path)
        except OSError:
            return False

    @staticmethod
    def _decode_jpeg(jpeg_bytes: bytes) -> Optional[np.ndarray]:
        frame = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        return frame

    def _collect_finished_clips(self, wait: bool) -> List[str]:
        finished_paths: List[str] = []
        pending: List[Tuple[str, Future]] = []
        for clip_path, future in self._clip_futures:
            if wait or future.done():
                try:
                    future.result()
                    self._clip_paths.append(clip_path)
                    finished_paths.append(clip_path)
                except Exception:
                    # Falhas de I/O nao devem derrubar o loop principal.
                    pass
            else:
                pending.append((clip_path, future))
        self._clip_futures = pending
        return finished_paths

    def finalize(
        self,
        ear_thresh: float,
        mar_thresh: float,
        pitch_thresh: float = 10.0,
    ) -> Dict[str, object]:
        """Finaliza auditoria: CSV, graficos e relatorio markdown."""
        if not self.cfg.enabled:
            return {"enabled": False}

        latest_ts = self._frame_buffer[-1][0] if self._frame_buffer else 0.0
        self.process_pending_event_clips(current_ts=latest_ts, force=True)
        self._collect_finished_clips(wait=True)

        if self._writer_pool is not None:
            self._writer_pool.shutdown(wait=True, cancel_futures=True)
            self._writer_pool = None

        metrics_csv = self._save_metrics_csv()
        try:
            chart_paths = self._save_charts(
                ear_thresh=ear_thresh,
                mar_thresh=mar_thresh,
                pitch_thresh=pitch_thresh,
            )
        except Exception as exc:
            # Grafico quebrado nao pode levar junto o CSV e o relatorio.
            print(f"[AUDITORIA] Falha ao gerar graficos: {exc}")
            chart_paths = []
        report_path = self._save_report(metrics_csv=metrics_csv, chart_paths=chart_paths)
        session_log = self._save_session_log()
        return {
            "enabled": True,
            "metrics_csv": metrics_csv,
            "charts": chart_paths,
            "report": report_path,
            "session_log": session_log,
            "clips": list(self._clip_paths),
        }

    @staticmethod
    def _write_text_with_retry(
        path: str,
        text: str,
        *,
        csv_mode: bool = False,
    ) -> None:
        """Grava texto com caminho absoluto e pequena tolerancia a falha de I/O."""
        abs_path = os.path.abspath(path)
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        open_kwargs = {"encoding": "utf-8"}
        if csv_mode:
            open_kwargs["newline"] = ""

        last_error: Optional[OSError] = None
        for attempt in range(3):
            try:
                with open(abs_path, "w", **open_kwargs) as fp:
                    fp.write(text)
                return
            except OSError as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.15 * (attempt + 1))
        if last_error is not None:
            raise last_error

    def _save_metrics_csv(self) -> str:
        csv_path = os.path.join(self._output_dir, "metricas_tempo_real.csv")
        fieldnames = [
            "timestamp",
            "ear",
            "mar",
            "pitch",
            "yaw",
            "roll",
            "pitch_delta",
            "fps",
            "drowsy_events",
            "yawn_events",
            "head_down_events",
        ]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(self._metrics)
        self._write_text_with_retry(csv_path, buffer.getvalue(), csv_mode=True)
        return csv_path

    def _save_charts(
        self,
        ear_thresh: float,
        mar_thresh: float,
        pitch_thresh: float = 10.0,
    ) -> List[str]:
        """Gera figuras academicas (TCC) a partir da serie temporal."""
        if not self._metrics:
            return []

        try:
            import matplotlib

            # Backend sem janela. Na Pi o padrao tenta abrir uma GUI (Tk/Qt)
            # que normalmente nao esta instalada, e o import morria aqui -
            # como a falha era engolida, os graficos sumiam sem aviso.
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:
            print(
                f"[AUDITORIA] Graficos nao gerados: falha ao carregar "
                f"matplotlib ({exc}). Instale com: pip install matplotlib"
            )
            return []

        # Limpa PNGs antigos com nomes legados para nao misturar na pasta.
        for legacy in (
            "ear_mar_tempo.png",
            "pitch_tempo.png",
            "fps_tempo.png",
            "eventos_acumulados.png",
        ):
            legacy_path = os.path.join(self._charts_dir, legacy)
            if os.path.isfile(legacy_path):
                try:
                    os.remove(legacy_path)
                except OSError:
                    pass

        t0 = self._metrics[0]["timestamp"]
        ts = [row["timestamp"] - t0 for row in self._metrics]
        ear = [row["ear"] for row in self._metrics]
        mar = [row["mar"] for row in self._metrics]
        pitch = [row.get("pitch", float("nan")) for row in self._metrics]
        pitch_delta = [row.get("pitch_delta", float("nan")) for row in self._metrics]
        fps = [row["fps"] for row in self._metrics]
        drowsy_events = [row["drowsy_events"] for row in self._metrics]
        yawn_events = [row["yawn_events"] for row in self._metrics]
        head_down_events = [
            row.get("head_down_events", 0.0) for row in self._metrics
        ]

        # O log e a referencia. Se a tela contou mais do que o log
        # guardou, o grafico segue o contador para nao esconder alerta.
        drowsy_times = self._chart_alert_times(
            "sonolencia", ts, drowsy_events, t0
        )
        yawn_times = self._chart_alert_times("bocejo", ts, yawn_events, t0)
        head_times = self._chart_alert_times(
            "cabeca_baixa", ts, head_down_events, t0
        )

        ts_a = np.asarray(ts, dtype=float)
        # Mesma janela em todos os graficos: 0 ate o fim da sessao.
        # Sem isso cada figura corta o eixo e um alerta de 30 s
        # parece ter acontecido no comeco daquele grafico.
        session_end = float(ts_a[-1]) if ts_a.size else 1.0
        if session_end <= 0.0:
            session_end = 1.0
        ear_a = np.asarray(ear, dtype=float)
        mar_a = np.asarray(mar, dtype=float)
        pitch_a = np.asarray(pitch, dtype=float)
        dp_a = np.asarray(pitch_delta, dtype=float)
        fps_a = np.asarray(fps, dtype=float)

        # Paleta fixa (legivel em PDF / projetor).
        c_ear = "#1f4e79"
        c_mar = "#c0392b"
        c_dp = "#d35400"
        c_pitch = "#b0b7bd"
        c_fps = "#6c3483"
        c_event = "#111111"
        c_thresh = "#2c3e50"
        c_zone_ear = "#5b9bd5"
        c_zone_mar = "#e8837a"
        c_zone_dp = "#f0b27a"

        chart_paths: List[str] = []

        # --- 01 EAR / sonolencia ---
        fig, ax = plt.subplots(figsize=(11.5, 4.8), facecolor="white")
        closed = ear_a < ear_thresh
        if np.any(closed):
            ax.fill_between(
                ts_a,
                ear_a,
                ear_thresh,
                where=closed,
                interpolate=True,
                color=c_zone_ear,
                alpha=0.35,
                label="Zona: olho fechado",
            )
        ax.plot(ts_a, ear_a, color=c_ear, linewidth=2.0, label="EAR (abertura ocular)")
        ax.axhline(
            ear_thresh,
            color=c_thresh,
            linestyle="--",
            linewidth=1.6,
            label=f"Limiar ({ear_thresh:g}) — abaixo = olho fechado",
        )
        self._mark_events_on_curve(
            ax, ts_a, ear_a, drowsy_times, c_event, "Alerta de sonolencia"
        )
        self._style_axes(
            ax,
            title="Grafico EAR",
            subtitle="Abaixo da linha pontilhada = olho fechado. Losangos pretos = alerta.",
            xlabel="Tempo (s)",
            ylabel="EAR (abertura dos olhos)",
        )
        ax.set_xlim(0.0, session_end)
        self._mark_minute_ticks(ax, session_end)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            framealpha=0.94,
            fontsize=8.5,
            borderaxespad=0.0,
        )
        path = os.path.join(self._charts_dir, "01_ear_sonolencia.png")
        self._save_fig(fig, path)
        chart_paths.append(path)

        # --- 02 MAR / bocejo ---
        fig, ax = plt.subplots(figsize=(11.5, 4.8), facecolor="white")
        open_mouth = mar_a > mar_thresh
        if np.any(open_mouth):
            ax.fill_between(
                ts_a,
                mar_thresh,
                mar_a,
                where=open_mouth,
                interpolate=True,
                color=c_zone_mar,
                alpha=0.32,
                label="Zona: boca aberta (bocejo)",
            )
        ax.plot(ts_a, mar_a, color=c_mar, linewidth=2.0, label="MAR (abertura da boca)")
        ax.axhline(
            mar_thresh,
            color=c_thresh,
            linestyle="--",
            linewidth=1.6,
            label=f"Limiar ({mar_thresh:g}) — acima = bocejo",
        )
        self._mark_events_on_curve(
            ax, ts_a, mar_a, yawn_times, c_event, "Alerta de bocejo"
        )
        self._style_axes(
            ax,
            title="Grafico MAR",
            subtitle="Acima da linha pontilhada = boca aberta. Losangos pretos = alerta.",
            xlabel="Tempo (s)",
            ylabel="MAR (abertura da boca)",
        )
        ax.set_xlim(0.0, session_end)
        self._mark_minute_ticks(ax, session_end)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            framealpha=0.94,
            fontsize=8.5,
            borderaxespad=0.0,
        )
        path = os.path.join(self._charts_dir, "02_mar_bocejo.png")
        self._save_fig(fig, path)
        chart_paths.append(path)

        # --- 03 Head pose dP ---
        fig, ax = plt.subplots(figsize=(11.5, 4.8), facecolor="white")
        valid_dp = np.isfinite(dp_a)
        down = valid_dp & (dp_a > pitch_thresh)
        if np.any(down):
            ax.fill_between(
                ts_a,
                pitch_thresh,
                dp_a,
                where=down,
                interpolate=True,
                color=c_zone_dp,
                alpha=0.35,
                label="Zona: cabeca baixa",
            )
        ax.plot(
            ts_a,
            pitch_a,
            color=c_pitch,
            linewidth=1.0,
            alpha=0.35,
            label="Pitch absoluto (so referencia)",
        )
        ax.plot(
            ts_a,
            dp_a,
            color=c_dp,
            linewidth=2.1,
            label="dP (quanto a cabeca baixou)",
        )
        ax.axhline(
            pitch_thresh,
            color=c_thresh,
            linestyle="--",
            linewidth=1.6,
            label=f"Limiar ({pitch_thresh:g}°) — acima = cabeca baixa",
        )
        ax.axhline(
            0.0,
            color="#7f8c8d",
            linestyle=":",
            linewidth=1.3,
            label="Baseline (0) — olhar para a camera",
        )
        self._mark_events_on_curve(
            ax, ts_a, dp_a, head_times, c_event, "Alerta de cabeca baixa"
        )
        self._style_axes(
            ax,
            title="Grafico Head pose",
            subtitle="dP acima da linha = cabeca mais baixa que o baseline. Losangos pretos = alerta.",
            xlabel="Tempo (s)",
            ylabel="dP (graus abaixo do baseline)",
        )
        ax.set_xlim(0.0, session_end)
        self._mark_minute_ticks(ax, session_end)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            framealpha=0.94,
            fontsize=8.5,
            borderaxespad=0.0,
        )
        path = os.path.join(self._charts_dir, "03_head_pose_dp.png")
        self._save_fig(fig, path)
        chart_paths.append(path)

        # --- 04 Resumo de eventos (barras + timeline) ---
        fig, (ax_bar, ax_tl) = plt.subplots(
            2,
            1,
            figsize=(11.5, 9.0),
            facecolor="white",
            gridspec_kw={"height_ratios": [1.15, 1.05]},
        )
        fig.subplots_adjust(
            top=0.90, bottom=0.08, left=0.12, right=0.96, hspace=0.72
        )
        labels = ["Sonolencia", "Bocejo", "Cabeca baixa"]
        totals = [
            int(drowsy_events[-1]) if drowsy_events else 0,
            int(yawn_events[-1]) if yawn_events else 0,
            int(head_down_events[-1]) if head_down_events else 0,
        ]
        bar_colors = [c_ear, c_mar, c_dp]
        bars = ax_bar.barh(
            labels, totals, color=bar_colors, edgecolor="white", height=0.62
        )
        for bar, total in zip(bars, totals):
            ax_bar.text(
                bar.get_width() + 0.08,
                bar.get_y() + bar.get_height() / 2.0,
                str(total),
                va="center",
                fontsize=12,
                fontweight="bold",
            )
        ax_bar.set_xlabel("Quantidade de alertas na sessao", fontsize=10)
        ax_bar.set_title(
            "Grafico de alertas\n"
            "Cada barra e o total acumulado ate o fim da gravacao.",
            fontsize=12,
            fontweight="bold",
            pad=14,
            linespacing=1.5,
        )
        ax_bar.set_xlim(0, max(totals + [1]) * 1.28)
        ax_bar.grid(True, axis="x", alpha=0.25, linestyle="--")
        ax_bar.set_axisbelow(True)
        ax_bar.tick_params(labelsize=10)
        for spine in ("top", "right"):
            ax_bar.spines[spine].set_visible(False)

        series = [
            (drowsy_times, 2, c_ear, "Sonolencia"),
            (yawn_times, 1, c_mar, "Bocejo"),
            (head_times, 0, c_dp, "Cabeca baixa"),
        ]
        for times, y, color, _label in series:
            if not times:
                continue
            ax_tl.vlines(times, y - 0.28, y + 0.28, colors=color, linewidth=2.4)
            ax_tl.scatter(
                times,
                [y] * len(times),
                color=color,
                s=90,
                zorder=3,
                edgecolors="white",
                linewidths=0.6,
            )
        ax_tl.set_yticks([0, 1, 2])
        ax_tl.set_yticklabels(["Cabeca baixa", "Bocejo", "Sonolencia"], fontsize=10)
        ax_tl.set_xlabel("Tempo (s)", fontsize=10)
        ax_tl.set_title(
            "Grafico de eventos\n"
            "Cada ponto e um alerta. Leia da esquerda (inicio) para a direita (fim).",
            fontsize=12,
            fontweight="bold",
            pad=14,
            linespacing=1.5,
        )
        ax_tl.set_ylim(-0.75, 2.75)
        ax_tl.set_xlim(0.0, session_end)
        self._mark_minute_ticks(ax_tl, session_end)
        ax_tl.grid(True, axis="x", alpha=0.25, linestyle="--")
        ax_tl.set_axisbelow(True)
        for spine in ("top", "right"):
            ax_tl.spines[spine].set_visible(False)

        path = os.path.join(self._charts_dir, "04_eventos_resumo.png")
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        chart_paths.append(path)

        # --- 05 FPS (auxiliar) ---
        fig, ax = plt.subplots(figsize=(11.5, 4.2), facecolor="white")
        valid_fps = np.isfinite(fps_a)
        if np.any(valid_fps):
            ax.fill_between(
                ts_a,
                fps_a,
                0,
                where=valid_fps,
                interpolate=True,
                color=c_fps,
                alpha=0.18,
                label="Area sob o FPS",
            )
        ax.plot(
            ts_a,
            fps_a,
            color=c_fps,
            linewidth=2.0,
            label="FPS (apos calibracao)",
        )
        if np.any(valid_fps):
            mean_fps = float(np.nanmean(fps_a))
            min_fps = float(np.nanmin(fps_a))
            max_fps = float(np.nanmax(fps_a))
            ax.axhline(
                mean_fps,
                color=c_thresh,
                linestyle="--",
                linewidth=1.4,
                label=(
                    f"Media {mean_fps:.1f}  |  min {min_fps:.1f}  |  max {max_fps:.1f}"
                ),
            )
        self._style_axes(
            ax,
            title="Grafico FPS",
            subtitle="Medido so depois da calibracao do head pose. Area = fluidez da sessao.",
            xlabel="Tempo (s)",
            ylabel="Quadros por segundo",
        )
        ax.set_xlim(0.0, session_end)
        self._mark_minute_ticks(ax, session_end)
        ax.legend(
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            framealpha=0.94,
            fontsize=8.5,
            borderaxespad=0.0,
        )
        path = os.path.join(self._charts_dir, "05_desempenho_fps.png")
        self._save_fig(fig, path)
        chart_paths.append(path)

        return chart_paths

    @staticmethod
    def _event_times_from_counters(
        ts: List[float],
        counters: List[float],
    ) -> List[float]:
        """Instantes em que o contador acumulado sobe (novo evento)."""
        times: List[float] = []
        prev = 0.0
        for t, value in zip(ts, counters):
            current = float(value)
            if current > prev:
                times.append(t)
            prev = current
        return times

    @staticmethod
    def _mark_events_on_curve(
        ax,
        ts: np.ndarray,
        values: np.ndarray,
        event_times: List[float],
        color: str,
        label: str,
    ) -> None:
        """Marca alertas sobre a curva (nao cobre o grafico com linhas verticais)."""
        if not event_times or ts.size == 0:
            return
        xs: List[float] = []
        ys: List[float] = []
        finite_idx = np.where(np.isfinite(values))[0]
        for t in event_times:
            idx = int(np.argmin(np.abs(ts - t)))
            y = values[idx]
            if y != y and finite_idx.size:
                idx = int(finite_idx[np.argmin(np.abs(ts[finite_idx] - t))])
                y = values[idx]
            if y != y:
                continue
            # X e o segundo real do alerta, igual nos outros graficos.
            xs.append(float(t))
            ys.append(float(y))
        if not xs:
            return
        ax.scatter(
            xs,
            ys,
            marker="D",
            s=55,
            color=color,
            zorder=5,
            edgecolors="white",
            linewidths=0.7,
            label=label,
        )

    @staticmethod
    def _passo_minutos(n_min: int) -> int:
        """Intervalo dos rotulos, para a linha de baixo continuar legivel.

        Ate 20 min: cada minuto. Depois o texto espaca (5, 10, 15, 30, 60)
        e, se ainda assim passar de 8 nomes, o passo cresce de hora em hora.
        """
        if n_min <= 20:
            return 1
        if n_min <= 45:
            return 5
        if n_min <= 90:
            return 10
        for passo in (15, 30, 60):
            if n_min // passo <= 8:
                return passo
        passo = 60
        while n_min // passo > 8:
            passo += 60
        return passo

    @staticmethod
    def _mark_minute_ticks(ax, session_end: float) -> None:
        """Mantem os segundos e marca os minutos na linha de baixo.

        O intervalo acompanha a duracao: sessao curta mostra cada minuto;
        1 hora mostra de 10 em 10; sessoes maiores espacam mais. Abaixo
        de 1 minuto nao ha marca extra.
        """
        try:
            n_min = int(float(session_end) // 60.0)
        except (TypeError, ValueError, OverflowError):
            return
        if n_min < 1:
            return
        import matplotlib.ticker as mticker

        passo = AuditManager._passo_minutos(n_min)
        minutos = list(range(passo, n_min + 1, passo))
        if not minutos:
            return

        ax.xaxis.set_minor_locator(mticker.FixedLocator([m * 60.0 for m in minutos]))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.tick_params(
            axis="x",
            which="minor",
            length=7,
            width=0.9,
            colors="#333333",
        )
        ax.tick_params(axis="x", which="major", pad=1, length=3.5)

        # Cada minuto so cabe em pe entre 8 e 20 min. Nos demais casos
        # o texto fica deitado, porque ja ha poucos rotulos.
        vertical = passo == 1 and n_min >= 8
        rotulos = [
            "1 minuto" if minuto == 1 else f"{minuto} minutos"
            for minuto in minutos
        ]
        secax = ax.secondary_xaxis(-0.18 if vertical else -0.14)
        secax.set_xticks([minuto * 60.0 for minuto in minutos])
        textos = secax.set_xticklabels(rotulos, fontsize=7.5 if vertical else 8)
        if vertical:
            for texto in textos:
                texto.set_rotation(90)
                texto.set_ha("right")
                texto.set_va("center")
                texto.set_rotation_mode("anchor")
        secax.tick_params(axis="x", length=0, pad=1, colors="#333333")
        secax.spines["bottom"].set_visible(False)
        ax.xaxis.labelpad = 118 if vertical else 46

    @staticmethod
    def _style_axes(ax, title: str, xlabel: str, ylabel: str, subtitle: str = "") -> None:
        ax.set_title(title, fontsize=13, fontweight="bold", pad=22)
        if subtitle:
            ax.text(
                0.0,
                1.015,
                subtitle,
                transform=ax.transAxes,
                fontsize=9,
                color="#555555",
                va="bottom",
            )
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.xaxis.labelpad = 8
        ax.grid(True, alpha=0.26, linestyle="--", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)

    @staticmethod
    def _save_fig(fig, path: str) -> None:
        fig.tight_layout()
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        import matplotlib.pyplot as plt

        plt.close(fig)

    _NOMES_ALERTA = {
        "sonolencia": "Sonolência",
        "bocejo": "Bocejo",
        "cabeca_baixa": "Cabeça baixa",
        "completo": "Completo",
    }

    def _nome_alerta(self, chave: str) -> str:
        return self._NOMES_ALERTA.get(str(chave), str(chave).replace("_", " ").capitalize())

    def _session_origin(self) -> Optional[float]:
        """Segundo 0 da sessao: o mesmo usado nos graficos."""
        if self._metrics:
            return float(self._metrics[0]["timestamp"])
        return self._log_t0

    def _chart_alert_times(
        self,
        event_type: str,
        ts: List[float],
        counters: List[float],
        origin: float,
    ) -> List[float]:
        """Segundos dos losangos e da linha do tempo.

        Prefere o log. Se o contador da curva subiu mais vezes do que o
        log registrou, usa essas subidas: o grafico mostra o que a tela
        contou.
        """
        logged = self._alert_times(event_type, origin)
        counted = self._event_times_from_counters(ts, counters)
        if len(counted) > len(logged):
            return counted
        return logged

    def _alert_times(self, event_type: str, origin: float) -> List[float]:
        """Segundos dos alertas desse tipo, iguais aos do log."""
        times: List[float] = []
        for alert in self._session_alerts:
            if alert["tipo"] != event_type:
                continue
            times.append(float(alert["ts"]) - origin)
        return times

    def _note_alert(self, event_type: str, event_ts: float) -> None:
        """Um alerta novo: terminal na hora e linha no log da sessao."""
        if self._log_t0 is None:
            self._log_t0 = event_ts
        nome = self._nome_alerta(event_type)
        self._session_alerts.append(
            {"ts": event_ts, "tipo": event_type, "nome": nome}
        )
        print(f"[ALERTA] {nome}")
        self._save_session_log(announce=False)

    def _save_session_log(self, announce: bool = True) -> str:
        """Texto curto da sessao, sem caminhos, para colar no TCC."""
        log_path = os.path.join(self._output_dir, "log_sessao.txt")
        agora = datetime.now().strftime("%d/%m/%Y %H:%M")

        origin = self._session_origin()
        if self._metrics and origin is not None:
            duracao = self._metrics[-1]["timestamp"] - origin
        elif self._session_alerts and origin is not None:
            duracao = float(self._session_alerts[-1]["ts"]) - origin
        else:
            duracao = 0.0

        drowsy_n = sum(1 for a in self._session_alerts if a["tipo"] == "sonolencia")
        yawn_n = sum(1 for a in self._session_alerts if a["tipo"] == "bocejo")
        head_n = sum(1 for a in self._session_alerts if a["tipo"] == "cabeca_baixa")
        momentos = []
        if origin is not None:
            momentos = [
                (float(a["ts"]) - origin, str(a["nome"]))
                for a in self._session_alerts
            ]

        linhas = [
            "REGISTRO DA SESSÃO",
            "",
            f"Data: {agora}",
            f"Duração: {duracao:.0f} s",
            "",
            "ALERTAS",
            f"Sonolência: {drowsy_n}",
            f"Bocejo: {yawn_n}",
            f"Cabeça baixa: {head_n}",
            "",
            "MOMENTO DOS ALERTAS",
        ]
        if momentos:
            for instante, nome in momentos:
                linhas.append(f"{instante:6.1f} s   {nome}")
        else:
            linhas.append("Nenhum alerta nesta sessão.")

        linhas.extend(["", "VÍDEOS GERADOS"])
        if self._session_clips:
            for i, clip in enumerate(self._session_clips, start=1):
                tipos = [self._nome_alerta(t) for t in clip["tipos"]]
                if len(tipos) == 1:
                    tipos_txt = tipos[0]
                elif len(tipos) == 2:
                    tipos_txt = f"{tipos[0]} e {tipos[1]}"
                else:
                    tipos_txt = ", ".join(tipos[:-1]) + f" e {tipos[-1]}"
                linhas.append(f"{i}. {self._nome_alerta(str(clip['rotulo']))}")
                linhas.append(f"   Tipos: {tipos_txt}")
                linhas.append(f"   Arquivo: {clip['arquivo']}")
                linhas.append("")
        else:
            linhas.append("Nenhum vídeo foi gerado nesta sessão.")
            linhas.append("")

        self._write_text_with_retry(log_path, "\n".join(linhas))
        if announce:
            print("[AUDITORIA] Log da sessão: outputs/auditoria/log_sessao.txt")
        return log_path

    def _save_report(self, metrics_csv: str, chart_paths: List[str]) -> str:
        report_path = os.path.join(self._output_dir, "relatorio_auditoria.md")
        lines = [
            "# Relatorio de auditoria\n\n",
            (
                "Figuras da sessao: zona colorida = alerta, losango preto = evento. "
                "As formulas de EAR/MAR/dP nao mudam.\n\n"
            ),
            f"- Clips de eventos gerados: {len(self._clip_paths)}\n",
            f"- CSV de metricas: `{metrics_csv}`\n",
            "- Graficos gerados:\n",
        ]
        if chart_paths:
            lines.extend(f"  - `{path}`\n" for path in chart_paths)
        else:
            lines.append("  - Nao disponivel (matplotlib ausente ou sem dados).\n")
        lines.append("- Clips exportados:\n")
        if self._clip_paths:
            lines.extend(f"  - `{path}`\n" for path in self._clip_paths)
        else:
            lines.append("  - Nenhum clip de evento foi gerado.\n")

        self._write_text_with_retry(report_path, "".join(lines))
        return report_path
