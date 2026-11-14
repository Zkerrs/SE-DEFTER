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
    pre_event_seconds: int = 6
    post_event_seconds: int = 6
    output_dir: str = "outputs/auditoria"
    # JPEG do buffer dos clips. 85: nitidez boa sem pesar demais na Pi.
    jpeg_quality: int = 85
    # Guarda 1 a cada N frames no buffer (clips ainda usam janela em segundos).
    # O FPS do MP4 e calculado pelos timestamps, entao stride 2 nao acelera.
    frame_stride: int = 2
    # Largura do frame no buffer (= resolucao de processamento).
    max_frame_width: int = 640


@dataclass
class MonitorConfig:
    """Configuracoes principais do monitor.

    A ideia e manter nomes autoexplicativos e valores padrao seguros.
    Assim, o projeto roda "de primeira", mas continua facil de calibrar.
    """

    # --- Camera / desempenho ---
    # Indice da camera no fallback V4L2 (/dev/videoN).
    webcam: int = 0

    # Resolucao de captura CSI (antes do resize para frame_width).
    camera_capture_width: int = 640
    camera_capture_height: int = 480
    camera_capture_fps: int = 30

    # Sem janela OpenCV (util em SSH). Sair com Ctrl+C.
    headless: bool = False

    # Espelha horizontalmente a captura (util se preview parecer invertido).
    camera_flip_h: bool = False

    # Rotacao da captura em graus: 0, 90, 180 ou 270.
    camera_rotate: int = 0

    # Mostra CAP/PROC no canto por 5s (diagnostico de resolucao).
    debug_frame: bool = False

    # Largura final do frame mostrado na tela (janela OpenCV).
    frame_width: int = 640

    # Processa deteccao/landmarks a cada N frames.
    # 1 = processa todos os frames, 2 = processa frame sim/frame nao.
    # Default em 1 para priorizar estabilidade visual/precisao.
    processing_stride: int = 1

    # Modo simples: Haar todo frame, gray cru, sem cache de bbox entre frames.
    # Recomendado na Pi com IMX219/IR (estilo funcionando/).
    simple_face_loop: bool = True

    # CLAHE no gray antes do detector/predictor (util no modo HOG avancado).
    use_clahe: bool = False

    # CLAHE so na imagem que vai para o predictor no modo simples.
    # O Haar continua no gray cru (e o que funciona no IR), mas os 68
    # pontos ganham contraste na palpebra - sem isso, de oculos e olho
    # fechado o predictor sobe os pontos para a armacao/sobrancelha.
    predictor_clahe: bool = True

    # Folga aplicada na caixa do Haar antes de chamar o predictor.
    # Embaixo e bem maior de proposito: o Haar corta no queixo e, de boca
    # aberta, a mandibula cairia fora da caixa.
    face_pad_top: float = 0.06
    face_pad_side: float = 0.06
    face_pad_bottom: float = 0.22

    # Roda o detector de rosto a cada N frames processados. O Haar e o
    # gargalo do frame; o predictor e as metricas continuam rodando em
    # todos os frames, so a caixa do rosto e reaproveitada. Se os
    # landmarks encostarem na borda da caixa, o Haar reengata na hora.
    face_detect_stride: int = 3

    # Escala da deteccao Haar/HOG. 0.75 na Pi: mais fluido; predictor continua
    # no gray em resolucao cheia (landmarks iguais).
    detector_scale: float = 0.75

    # Upsample do HOG dlib (0=rapido, 1=mais preciso no IR se perder lock).
    hog_upsample: int = 0

    # EMA do desenho quando lock estavel (0 = sempre instantaneo).
    # Afeta so o overlay; EAR/MAR/dP continuam usando o valor bruto.
    overlay_smooth_alpha: float = 0.35

    # Quantidade maxima de rostos processados por frame (ordenados por area).
    # Para uso individual, 1 reduz bastante custo e melhora FPS.
    max_faces: int = 1

    # --- Sonolencia (EAR) ---
    # O EAR de olho aberto varia muito por pessoa (formato do olho, oculos,
    # angulo). Por isso o limiar e RELATIVO: mede o EAR de olho aberto na
    # calibracao e conta como fechado quando ele cai para esta fracao do
    # valor medido. 0.72 = fechou quando o olho esta com 72% da abertura
    # normal. Menor = precisa fechar mais para contar.
    eye_open_ratio_thresh: float = 0.72

    # Histerese de saida, tambem em fracao do EAR de repouso: o timer so
    # libera quando o olho volta a 0.72 + 0.10 = 82% da abertura normal.
    eye_ratio_release_margin: float = 0.10

    # Limiar absoluto usado so enquanto a calibracao do olho nao terminou.
    eye_ar_thresh: float = 0.27
    eye_ar_release_margin: float = 0.04

    # Tempo minimo (em segundos) com EAR baixo para disparar sonolencia.
    # Exemplo: 1.0 = precisa ficar aproximadamente 1 segundo com olho fechado.
    eye_closed_seconds: float = 1.0

    # EMA do EAR bruto (reduz jitter de landmarks/captura no HUD e na regra).
    # Maior = reage mais rapido; menor = mais estavel. Tipico: 0.20 a 0.35.
    ear_smooth_alpha: float = 0.22

    # Suprime contagem de sonolencia (EAR) quando a cabeca baixa (dP alto).
    # Limiar menor que head_pitch_down_thresh; evita falso EAR por angulo.
    ear_suppress_pitch_delta: float = 18.0

    # Histerese de saida da supressao: volta a contar EAR quando dP cai abaixo disso.
    ear_suppress_pitch_release_margin: float = 5.0

    # --- Bocejo (MAR) ---
    # O MAR vem do contorno EXTERNO da boca (ver metrics.py), estavel no IR
    # mas com valor de repouso que varia muito de rosto para rosto (labio
    # mais grosso, distancia da camera). Por isso o limiar e RELATIVO: mede
    # o MAR de repouso nos primeiros segundos e dispara pelo quanto subiu,
    # igual ao head pose. Limiar absoluto travava o alerta ligado.
    mar_delta_thresh: float = 0.22

    # Tempo minimo com MAR alto para contar bocejo.
    yawn_open_seconds: float = 0.8

    # Intervalo minimo entre contagens consecutivas de bocejo.
    yawn_cooldown_seconds: float = 3.0

    # Histerese de saida: so libera o timer quando o delta cai para
    # mar_delta_thresh - mar_release_margin.
    mar_release_margin: float = 0.07

    # EMA do MAR bruto (reduz jitter que zerava o timer de bocejo).
    mar_smooth_alpha: float = 0.30

    # Adaptacao lenta do MAR de repouso quando a boca esta fechada.
    mar_baseline_alpha: float = 0.01

    # So adapta o repouso se o delta estiver abaixo desta faixa.
    mar_baseline_idle_band: float = 0.08

    # Teto de duracao de um bocejo. Passou disso, o repouso medido estava
    # errado (boca aberta na calibracao): reancora e destrava o alerta.
    yawn_max_seconds: float = 8.0

    # --- Head pose ---
    # Limiar RELATIVO de inclinacao (delta em graus acima do baseline).
    # Baseline e medido nos primeiros segundos olhando para a camera.
    # Valores menores = mais sensivel. Tipico: 25 a 45 graus.
    # 42 exigia abaixar demais a cabeca para disparar.
    head_pitch_down_thresh: float = 28.0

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

    # Com o MAR este tanto acima do repouso a mandibula ja desceu o
    # suficiente para puxar o queixo (shape[8]), que entra no calculo do
    # pitch. Dai para cima o pitch congela, para abrir a boca nao virar
    # alerta de cabeca baixa. Fica abaixo de mar_delta_thresh.
    pose_freeze_mar_delta: float = 0.14

    # --- Modelos / UI ---
    # Caminho do modelo de landmarks faciais (68 pontos).
    # Arquivo obrigatorio para calcular EAR/MAR e head pose.
    predictor_path: str = "models/shape_predictor_68_face_landmarks.dat"

    # Define se usa Haar cascade (OpenCV) ao inves de HOG (dlib).
    # Padrao True na Pi (modo simples); use --use-hog no modo avancado.
    use_haar_detector: bool = True

    # Caminho do arquivo Haar cascade, usado apenas quando --use-haar estiver ativo.
    haar_path: str = "models/haarcascade_frontalface_default.xml"

    # Mostra ou oculta os contornos de olhos e boca na interface.
    show_landmarks: bool = True

    # Mostra EAR/MAR/dP/YAW/ROLL/FPS na tela. Pode ser ligado em tempo
    # de execucao com a tecla "m" (util para calibrar sem poluir a tela).
    # Calculo, alertas e auditoria continuam iguais com ele desligado.
    show_metrics_overlay: bool = False

    # Imprime no terminal o tempo medio gasto em cada etapa do frame.
    # Serve para descobrir onde o FPS esta indo sem precisar chutar.
    profile: bool = False

    # Titulo da janela do OpenCV.
    window_title: str = "Monitor de Sonolencia e Bocejo"

    # Largura da janela de exibicao. Serve so para ampliar a imagem na
    # tela; o processamento continua em frame_width, entao aumentar aqui
    # nao custa FPS de deteccao.
    display_width: int = 960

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
        "--no-simple-loop",
        action="store_true",
        help=(
            "Modo avancado: HOG com tracking/cache entre frames. "
            "Padrao: modo simples (Haar todo frame, estilo funcionando/)."
        ),
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        help="Aplica CLAHE no gray antes do detector (modo HOG/IR).",
    )
    parser.add_argument(
        "--no-clahe",
        action="store_true",
        help="Desliga CLAHE mesmo no modo avancado.",
    )
    parser.add_argument(
        "--face-detect-stride",
        type=int,
        default=None,
        help=(
            "Roda o detector de rosto a cada N frames processados. "
            "Modo simples: 1. Modo avancado (HOG): padrao 8. Ex.: 8."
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
        "--hog-upsample",
        type=int,
        choices=[0, 1, 2],
        default=default_cfg.hog_upsample,
        help="Upsample do HOG dlib. 0=rapido; 1=mais preciso no IR (padrao).",
    )
    parser.add_argument(
        "--overlay-smooth-alpha",
        type=float,
        default=default_cfg.overlay_smooth_alpha,
        help=(
            "EMA do desenho com lock estavel (>=8 frames). "
            "0=instantaneo. Ex.: 0.08."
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
            "Limiar EAR para sonolencia. Se EAR ficar abaixo desse valor por "
            "um tempo, dispara alerta. Ex.: 0.25."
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
        dest="mar_delta_thresh",
        type=float,
        default=default_cfg.mar_delta_thresh,
        help=(
            "Quanto o MAR precisa subir ACIMA do repouso medido na "
            "calibracao para contar bocejo. Maior = mais seletivo. "
            "Ex.: 0.22. --yawn-thresh e alias."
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
        help="Forca Haar (padrao no modo simples).",
    )
    parser.add_argument(
        "--use-hog",
        action="store_true",
        help=(
            "Forca HOG dlib. No modo avancado (--no-simple-loop) e o padrao "
            "se --use-haar nao for passado."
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
        "--display-width",
        type=int,
        default=default_cfg.display_width,
        help=(
            "Largura da janela de exibicao em pixels. So amplia a imagem "
            "na tela, nao muda a resolucao de processamento. 0 = tamanho "
            "original. Ex.: 960."
        ),
    )
    parser.add_argument(
        "--no-predictor-clahe",
        action="store_true",
        help=(
            "Desliga o CLAHE aplicado na imagem do predictor no modo "
            "simples (volta ao gray cru dos 68 pontos)."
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
        "--show-metrics",
        action="store_true",
        help=(
            "Ja abre mostrando EAR/MAR/dP/YAW/ROLL/FPS. "
            "A tecla 'm' liga e desliga durante a execucao."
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
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Sem janela OpenCV (SSH). Encerre com Ctrl+C.",
    )
    parser.add_argument(
        "--camera-width",
        type=int,
        default=default_cfg.camera_capture_width,
        help="Largura de captura CSI via libcamera. Ex.: 640.",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=default_cfg.camera_capture_height,
        help="Altura de captura CSI via libcamera. Ex.: 480.",
    )
    parser.add_argument(
        "--camera-fps",
        type=int,
        default=default_cfg.camera_capture_fps,
        help="FPS de captura CSI via libcamera. Ex.: 30.",
    )
    parser.add_argument(
        "--camera-flip-h",
        action="store_true",
        help="Espelha a captura horizontalmente.",
    )
    parser.add_argument(
        "--camera-rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=default_cfg.camera_rotate,
        help="Rotaciona a captura (graus). Ex.: 180 para camera de ponta-cabeca.",
    )
    parser.add_argument(
        "--debug-frame",
        action="store_true",
        help="Mostra resolucao CAP/PROC no canto por 5 segundos.",
    )

    # Parse final dos argumentos informados pelo usuario.
    args = parser.parse_args()

    if args.use_hog and args.use_haar:
        parser.error("Use apenas um: --use-hog ou --use-haar.")
    if args.clahe and args.no_clahe:
        parser.error("Use apenas um: --clahe ou --no-clahe.")

    simple_face_loop = not args.no_simple_loop
    if args.use_hog:
        use_haar_detector = False
    elif args.use_haar:
        use_haar_detector = True
    elif simple_face_loop:
        use_haar_detector = True
    else:
        use_haar_detector = False

    if args.no_clahe:
        use_clahe = False
    elif args.clahe:
        use_clahe = True
    else:
        use_clahe = not simple_face_loop

    if simple_face_loop:
        face_detect_stride = (
            max(1, args.face_detect_stride)
            if args.face_detect_stride is not None
            else default_cfg.face_detect_stride
        )
    elif args.face_detect_stride is not None:
        face_detect_stride = max(1, args.face_detect_stride)
    else:
        face_detect_stride = 8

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
        camera_capture_width=max(160, args.camera_width),
        camera_capture_height=max(120, args.camera_height),
        camera_capture_fps=max(1, args.camera_fps),
        headless=args.headless,
        camera_flip_h=args.camera_flip_h,
        camera_rotate=args.camera_rotate,
        debug_frame=args.debug_frame,
        frame_width=args.width,
        processing_stride=max(1, args.stride),
        simple_face_loop=simple_face_loop,
        use_clahe=use_clahe,
        face_detect_stride=face_detect_stride,
        detector_scale=min(1.0, max(0.3, args.detector_scale)),
        hog_upsample=max(0, min(2, args.hog_upsample)),
        overlay_smooth_alpha=min(1.0, max(0.0, args.overlay_smooth_alpha)),
        max_faces=max(1, args.max_faces),
        eye_ar_thresh=args.eye_thresh,
        eye_closed_seconds=args.eye_seconds,
        eye_ar_release_margin=default_cfg.eye_ar_release_margin,
        eye_open_ratio_thresh=default_cfg.eye_open_ratio_thresh,
        eye_ratio_release_margin=default_cfg.eye_ratio_release_margin,
        face_pad_top=default_cfg.face_pad_top,
        face_pad_side=default_cfg.face_pad_side,
        face_pad_bottom=default_cfg.face_pad_bottom,
        ear_smooth_alpha=default_cfg.ear_smooth_alpha,
        ear_suppress_pitch_delta=default_cfg.ear_suppress_pitch_delta,
        ear_suppress_pitch_release_margin=default_cfg.ear_suppress_pitch_release_margin,
        mar_delta_thresh=args.mar_delta_thresh,
        yawn_open_seconds=max(0.0, args.yawn_seconds),
        yawn_cooldown_seconds=default_cfg.yawn_cooldown_seconds,
        mar_release_margin=default_cfg.mar_release_margin,
        mar_smooth_alpha=default_cfg.mar_smooth_alpha,
        mar_baseline_alpha=default_cfg.mar_baseline_alpha,
        mar_baseline_idle_band=default_cfg.mar_baseline_idle_band,
        yawn_max_seconds=default_cfg.yawn_max_seconds,
        head_pitch_down_thresh=args.pitch_thresh,
        head_down_seconds=args.pitch_seconds,
        head_pose_calib_seconds=max(1.0, args.pitch_calib_seconds),
        head_down_release_margin=default_cfg.head_down_release_margin,
        pitch_smooth_alpha=default_cfg.pitch_smooth_alpha,
        pitch_baseline_alpha=default_cfg.pitch_baseline_alpha,
        pitch_baseline_idle_band=default_cfg.pitch_baseline_idle_band,
        pose_freeze_mar_delta=default_cfg.pose_freeze_mar_delta,
        predictor_path=args.predictor,
        use_haar_detector=use_haar_detector,
        haar_path=args.haar,
        show_landmarks=not args.hide_landmarks,
        show_metrics_overlay=args.show_metrics,
        display_width=max(0, args.display_width),
        profile=args.profile,
        predictor_clahe=not args.no_predictor_clahe,
        audit=audit,
    )
