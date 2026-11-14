"""Configuracao e argumentos da aplicacao.

Centralizar a configuracao em um unico arquivo facilita:
- manutencao dos parametros;
- reproducao de testes;
- entendimento do comportamento da aplicacao.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import argparse


@dataclass
class AuditConfig:
    """Parametros de auditoria.

    Usada pelo AuditManager (clips, CSV, graficos) e montada via CLI
    em MonitorConfig.audit.
    """

    enabled: bool = True
    pre_event_seconds: int = 7
    post_event_seconds: int = 7
    output_dir: str = "outputs/auditoria"
    jpeg_quality: int = 70
    # Guarda 1 a cada N frames no buffer (clips ainda usam janela em segundos).
    frame_stride: int = 2
    # Largura maxima do frame no buffer (reduz custo de encode).
    max_frame_width: int = 480


@dataclass
class MonitorConfig:
    """Configuracoes principais do monitor.

    A ideia e manter nomes autoexplicativos e valores padrao seguros.
    Assim, o projeto roda "de primeira", mas continua facil de calibrar.
    """

    # --- Camera / desempenho ---
    # Indice da camera no sistema operacional.
    # 0 = webcam principal, 1/2... = outras cameras conectadas.
    webcam: int = 0

    # Largura final do frame mostrado na tela.
    # Valores maiores melhoram visual, mas exigem mais processamento.
    frame_width: int = 640

    # Processa deteccao/landmarks a cada N frames.
    # 1 = processa todos os frames, 2 = processa frame sim/frame nao.
    # Default em 1 para priorizar estabilidade visual/precisao.
    processing_stride: int = 1

    # Roda o detector de rosto (HOG/Haar) a cada N frames processados.
    # Nos intermediarios reusa a ultima caixa e so calcula landmarks.
    # 1 = detecta todo frame; 3 = bom equilibrio FPS/qualidade.
    face_detect_stride: int = 3

    # Escala aplicada no frame em cinza durante a deteccao de rostos.
    # Ex.: 0.75 reduz carga de CPU com boa qualidade geral.
    detector_scale: float = 0.75

    # Quantidade maxima de rostos processados por frame (ordenados por area).
    # Para uso individual, 1 reduz bastante custo e melhora FPS.
    max_faces: int = 1

    # --- Sonolencia (EAR) ---
    # Limiar do EAR (Eye Aspect Ratio).
    # Quanto menor o EAR, mais fechado esta o olho.
    # Se EAR < eye_ar_thresh por tempo suficiente, entra alerta de sonolencia.
    eye_ar_thresh: float = 0.27

    # Tempo minimo (em segundos) com EAR baixo para disparar sonolencia.
    # Exemplo: 1.0 = precisa ficar aproximadamente 1 segundo com olho fechado.
    eye_closed_seconds: float = 1.0

    # Histerese de saida do EAR absoluto: so libera o timer quando
    # EAR >= eye_ar_thresh + eye_ar_release_margin (evita reset por 1 frame).
    # Vale apenas se --eye-thresh for passado. O padrao e relativo.
    eye_ar_release_margin: float = 0.04

    # Abertura normal varia por pessoa. Sem --eye-thresh, os 2,5 s de
    # calibracao medem o olho aberto e o fechado e uma fracao disso.
    # 0.72 = conta fechado quando o olho fica com 72% da abertura normal.
    eye_open_ratio_thresh: float = 0.72

    # O alerta so some quando o olho volta a 72% + 10% = 82% do normal.
    # Assim a abertura de sempre libera o aviso, sem precisar abrir mais.
    eye_ratio_release_margin: float = 0.10

    # True só quando o usuario passou --eye-thresh: ai o numero e absoluto.
    eye_use_absolute: bool = False

    # EMA do EAR bruto (reduz jitter de landmarks/captura no HUD e na regra).
    # Maior = reage mais rapido; menor = mais estavel. Tipico: 0.20 a 0.35.
    ear_smooth_alpha: float = 0.22

    # Suprime contagem de sonolencia (EAR) quando a cabeca baixa (dP alto).
    # Limiar menor que head_pitch_down_thresh; evita falso EAR por angulo.
    ear_suppress_pitch_delta: float = 18.0

    # Histerese de saida da supressao: volta a contar EAR quando dP cai abaixo disso.
    ear_suppress_pitch_release_margin: float = 5.0

    # --- Bocejo (MAR) ---
    # Limiar de bocejo baseado em MAR (Mouth Aspect Ratio).
    # Quanto maior o valor, mais "aberta" deve estar a boca para alertar.
    # 0.55 pega bocejo real; boca fechada fica ~0.06 e fala fica abaixo.
    mar_thresh: float = 0.55

    # Tempo minimo com MAR alto para contar bocejo.
    yawn_open_seconds: float = 0.8

    # Intervalo minimo entre contagens consecutivas de bocejo.
    yawn_cooldown_seconds: float = 3.0

    # Histerese de saida do MAR: so libera o timer quando
    # MAR <= mar_thresh - mar_release_margin.
    mar_release_margin: float = 0.08

    # EMA do MAR bruto (reduz jitter que zerava o timer de bocejo).
    # Maior = reage mais rapido; menor = mais estavel. Tipico: 0.20 a 0.35.
    mar_smooth_alpha: float = 0.25

    # --- Head pose ---
    # Limiar RELATIVO de inclinacao (delta em graus acima do baseline).
    # Baseline e medido nos primeiros segundos olhando para a camera.
    # Valores menores = mais sensivel. Tipico: 30 a 45 graus.
    head_pitch_down_thresh: float = 42.0

    # Tempo minimo (em segundos) com cabeca inclinada para baixo
    # antes de disparar o alerta de head pose / sonolencia.
    head_down_seconds: float = 1.6

    # Segundos iniciais de calibracao do baseline (olhe para a camera).
    head_pose_calib_seconds: float = 2.5

    # Histerese de saida do head-down: exit = enter - margin.
    head_down_release_margin: float = 3.0

    # EMA do pitch bruto (maior = reage mais rapido ao ninar).
    pitch_smooth_alpha: float = 0.30

    # Adaptacao lenta do baseline quando o usuario esta no neutro.
    pitch_baseline_alpha: float = 0.015

    # So adapta baseline se |delta| estiver abaixo desta faixa.
    pitch_baseline_idle_band: float = 4.0

    # --- Modelos / UI ---
    # Caminho do modelo de landmarks faciais (68 pontos).
    # Arquivo obrigatorio para calcular EAR/MAR e head pose.
    predictor_path: str = "models/shape_predictor_68_face_landmarks.dat"

    # Define se usa Haar cascade (OpenCV) ao inves de HOG (dlib).
    # False = usa HOG (geralmente melhor qualidade).
    # True = usa Haar (pode ser mais rapido em alguns PCs).
    use_haar_detector: bool = False

    # Caminho do arquivo Haar cascade, usado apenas quando --use-haar estiver ativo.
    haar_path: str = "models/haarcascade_frontalface_default.xml"

    # Mostra ou oculta os contornos de olhos e boca na interface.
    show_landmarks: bool = True

    # Mostra ou oculta EAR/MAR/dP/YAW/ROLL/FPS na tela.
    # True = volta a exibir as metricas. False = so eventos + calibracao.
    # Calculo, alertas e auditoria continuam iguais.
    show_metrics_overlay: bool = False

    # Imprime no terminal o tempo medio gasto em cada etapa do frame.
    # Serve para descobrir onde o FPS esta indo sem precisar chutar.
    profile: bool = False

    # Titulo da janela do OpenCV.
    window_title: str = "Monitor de Sonolencia e Bocejo"

    # --- Auditoria (unica fonte: AuditConfig) ---
    audit: AuditConfig = field(default_factory=AuditConfig)

    def to_audit_config(self) -> AuditConfig:
        """Retorna copia da config de auditoria para o AuditManager."""
        return replace(self.audit)


def build_config_from_args() -> MonitorConfig:
    """Le argumentos de linha de comando e monta a configuracao.

    Exemplos:
        python main.py --webcam 0
        python main.py --eye-thresh 0.24 --eye-seconds 1.2
    """
    # Usa uma instancia padrao para manter "um unico lugar da verdade"
    # para valores default. Assim, editar MonitorConfig/AuditConfig reflete na CLI.
    default_cfg = MonitorConfig()
    default_audit = default_cfg.audit

    parser = argparse.ArgumentParser(
        description="Deteccao de sonolencia e bocejo (EAR + MAR + Head Pose)."
    )
    parser.add_argument(
        "--webcam",
        type=int,
        default=default_cfg.webcam,
        help=(
            "Indice da webcam no sistema. Ex.: 0 (principal), 1 (secundaria)."
        ),
    )
    parser.add_argument(
        "--width",
        type=int,
        default=default_cfg.frame_width,
        help=(
            "Largura do frame exibido. Ex.: 640, 800, 1024 "
            "(maior = mais detalhado e mais pesado)."
        ),
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=default_cfg.processing_stride,
        help=(
            "Processa landmarks/metricas a cada N frames. "
            "Ex.: 1 (todos), 2 (intercalado)."
        ),
    )
    parser.add_argument(
        "--face-detect-stride",
        type=int,
        default=default_cfg.face_detect_stride,
        help=(
            "Roda o detector de rosto (HOG) a cada N frames processados. "
            "1 = todo frame; 3 = mais FPS (padrao)."
        ),
    )
    parser.add_argument(
        "--detector-scale",
        type=float,
        default=default_cfg.detector_scale,
        help=(
            "Escala da imagem para deteccao facial. "
            "Menor = mais rapido; muito baixo pode reduzir precisao. Ex.: 0.75."
        ),
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=default_cfg.max_faces,
        help=(
            "Numero maximo de rostos processados por frame, "
            "priorizando os maiores. Ex.: 1."
        ),
    )
    parser.add_argument(
        "--eye-thresh",
        type=float,
        default=default_cfg.eye_ar_thresh,
        help=(
            "Limiar EAR absoluto. Sem este argumento, o fechado e 72 por cento "
            "da abertura medida nos 2,5 s iniciais, com o olho na abertura "
            "normal. Ex.: 0.25."
        ),
    )
    parser.add_argument(
        "--eye-seconds",
        type=float,
        default=default_cfg.eye_closed_seconds,
        help=(
            "Tempo em segundos com EAR abaixo do limiar para alertar "
            "sonolencia. Ex.: 1.0."
        ),
    )
    parser.add_argument(
        "--mar-thresh",
        "--yawn-thresh",
        dest="mar_thresh",
        type=float,
        default=default_cfg.mar_thresh,
        help=(
            "Limiar de bocejo pelo MAR (Mouth Aspect Ratio). "
            "Maior = mais seletivo. Ex.: 0.55. --yawn-thresh e alias."
        ),
    )
    parser.add_argument(
        "--yawn-seconds",
        type=float,
        default=default_cfg.yawn_open_seconds,
        help=(
            "Tempo minimo em segundos com MAR acima do limiar para "
            "contar bocejo. Ex.: 0.8."
        ),
    )
    parser.add_argument(
        "--pitch-thresh",
        type=float,
        default=default_cfg.head_pitch_down_thresh,
        help=(
            "Limiar RELATIVO de pitch (graus acima do baseline) para "
            "cabeca baixa. Menor = mais sensivel. Ex.: 42.0."
        ),
    )
    parser.add_argument(
        "--pitch-seconds",
        type=float,
        default=default_cfg.head_down_seconds,
        help=(
            "Tempo em segundos com cabeca baixa para alertar. Ex.: 1.6."
        ),
    )
    parser.add_argument(
        "--pitch-calib-seconds",
        type=float,
        default=default_cfg.head_pose_calib_seconds,
        help=(
            "Segundos iniciais para calibrar o baseline do head pose "
            "(olhe para a camera). Ex.: 2.5."
        ),
    )
    parser.add_argument(
        "--predictor",
        default=default_cfg.predictor_path,
        help=(
            "Caminho do arquivo de landmarks (shape_predictor_68_face_landmarks.dat)."
        ),
    )
    parser.add_argument(
        "--haar",
        default=default_cfg.haar_path,
        help="Caminho do arquivo Haar cascade (usado com --use-haar).",
    )
    parser.add_argument(
        "--use-haar",
        action="store_true",
        help=(
            "Ativa detector Haar no lugar do HOG (dlib). "
            "Pode ser mais rapido, mas varia em precisao."
        ),
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help=(
            "Imprime a cada 5s o tempo medio por etapa do frame "
            "(captura, deteccao, auditoria, tela). Util para achar gargalo."
        ),
    )
    parser.add_argument(
        "--hide-landmarks",
        action="store_true",
        help=(
            "Oculta contornos de olhos e boca para uma interface mais limpa."
        ),
    )
    parser.add_argument(
        "--disable-audit",
        action="store_true",
        help="Desativa registro de auditoria (clips, CSV e graficos).",
    )
    parser.add_argument(
        "--audit-seconds",
        type=int,
        default=default_audit.pre_event_seconds,
        help=(
            "Janela pre-evento da auditoria em segundos. "
            "Ex.: 30 (grava os 30s anteriores ao evento)."
        ),
    )
    parser.add_argument(
        "--audit-post-seconds",
        type=int,
        default=default_audit.post_event_seconds,
        help=(
            "Janela pos-evento da auditoria em segundos. "
            "Ex.: 10 (grava 10s apos o evento)."
        ),
    )
    parser.add_argument(
        "--audit-dir",
        default=default_audit.output_dir,
        help="Diretorio de saida dos artefatos de auditoria.",
    )

    # Parse final dos argumentos informados pelo usuario.
    args = parser.parse_args()

    audit = AuditConfig(
        enabled=not args.disable_audit,
        pre_event_seconds=max(5, args.audit_seconds),
        post_event_seconds=max(0, args.audit_post_seconds),
        output_dir=args.audit_dir,
        jpeg_quality=default_audit.jpeg_quality,
        frame_stride=default_audit.frame_stride,
        max_frame_width=default_audit.max_frame_width,
    )

    # Mapeia os argumentos para o dataclass principal.
    return MonitorConfig(
        webcam=args.webcam,
        frame_width=args.width,
        processing_stride=max(1, args.stride),
        face_detect_stride=max(1, args.face_detect_stride),
        detector_scale=min(1.0, max(0.3, args.detector_scale)),
        max_faces=max(1, args.max_faces),
        eye_ar_thresh=args.eye_thresh,
        eye_closed_seconds=args.eye_seconds,
        eye_ar_release_margin=default_cfg.eye_ar_release_margin,
        eye_open_ratio_thresh=default_cfg.eye_open_ratio_thresh,
        eye_ratio_release_margin=default_cfg.eye_ratio_release_margin,
        eye_use_absolute=abs(args.eye_thresh - default_cfg.eye_ar_thresh) > 1e-6,
        ear_smooth_alpha=default_cfg.ear_smooth_alpha,
        ear_suppress_pitch_delta=default_cfg.ear_suppress_pitch_delta,
        ear_suppress_pitch_release_margin=default_cfg.ear_suppress_pitch_release_margin,
        mar_thresh=args.mar_thresh,
        yawn_open_seconds=max(0.0, args.yawn_seconds),
        yawn_cooldown_seconds=default_cfg.yawn_cooldown_seconds,
        mar_release_margin=default_cfg.mar_release_margin,
        mar_smooth_alpha=default_cfg.mar_smooth_alpha,
        head_pitch_down_thresh=args.pitch_thresh,
        head_down_seconds=args.pitch_seconds,
        head_pose_calib_seconds=max(1.0, args.pitch_calib_seconds),
        head_down_release_margin=default_cfg.head_down_release_margin,
        pitch_smooth_alpha=default_cfg.pitch_smooth_alpha,
        pitch_baseline_alpha=default_cfg.pitch_baseline_alpha,
        pitch_baseline_idle_band=default_cfg.pitch_baseline_idle_band,
        predictor_path=args.predictor,
        use_haar_detector=args.use_haar,
        haar_path=args.haar,
        show_landmarks=not args.hide_landmarks,
        profile=args.profile,
        audit=audit,
    )
