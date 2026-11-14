"""Calculos de metricas faciais (EAR, MAR, distancia labial e head pose).

As metricas sao derivadas dos 68 pontos faciais (landmarks) do dlib:
- EAR: mede abertura dos olhos (baixo = olho fechado);
- MAR: mede abertura interna da boca (usado no alerta de bocejo);
- Distancia labial: helper opcional (nao usado no pipeline ativo);
- Head pose: angulos de inclinacao (pitch/yaw/roll) via solvePnP + pitch geometrico.
"""

from typing import Optional, Tuple

from scipy.spatial import distance as dist
import cv2
import numpy as np

# Modelo 3D generico (mm) alinhado aos landmarks 2D usados em estimate_head_pose.
# Ordem: ponta do nariz, queixo, canto esquerdo do olho esquerdo,
# canto direito do olho direito, canto esquerdo da boca, canto direito da boca.
_HEAD_MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)


def eye_aspect_ratio(eye: np.ndarray) -> float:
    """Calcula o EAR (Eye Aspect Ratio) para um olho.

    Formula classica:
        EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    # Distancias verticais entre pares de pontos da palpebra.
    vertical_1 = dist.euclidean(eye[1], eye[5])
    vertical_2 = dist.euclidean(eye[2], eye[4])
    # Distancia horizontal do olho.
    horizontal = dist.euclidean(eye[0], eye[3])

    # Protecao contra divisao por zero em casos de deteccao anomala.
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def mouth_aspect_ratio(shape: np.ndarray) -> float:
    """Calcula o MAR (Mouth Aspect Ratio) usando o contorno EXTERNO.

    Os pontos internos (60-67) sao os menos confiaveis dos 68 no IR de
    baixa resolucao: eles colapsam uns sobre os outros e o MAR ficava
    perto de zero mesmo de boca aberta, por isso o bocejo nao disparava.
    O contorno externo e bem mais estavel; em troca, o valor de repouso
    sobe (a espessura do labio entra na conta).

    As tres aberturas entram pela mediana. Quando concordam, o numero e
    o mesmo da media; quando um ponto escorrega (brilho do IR, labio no
    dente), ele nao puxa o MAR. A escala nao muda, entao o limiar relativo
    continua valendo.

    Formula:
        MAR = (3 * mediana das aberturas) / (2 * ||49-55||)
    No vetor 0-based do Python, os pontos sao 48..58.
    """
    verticals = (
        dist.euclidean(shape[50], shape[58]),
        dist.euclidean(shape[51], shape[57]),
        dist.euclidean(shape[52], shape[56]),
    )
    horizontal = dist.euclidean(shape[48], shape[54])

    # Protecao para casos extremos de landmarks degenerados.
    if horizontal == 0:
        return 0.0
    verticals_sorted = sorted(verticals)
    return (3.0 * verticals_sorted[1]) / (2.0 * horizontal)


def lip_distance(shape: np.ndarray) -> float:
    """Helper opcional: distancia vertical media entre labios (pixels).

    Nao entra no pipeline de alerta atual (bocejo usa MAR). Mantido para
    experimentos/testes comparativos fora do loop principal.
    """
    # Junta subconjuntos de pontos do labio superior e inferior.
    top_lip = np.concatenate((shape[50:53], shape[61:64]))
    low_lip = np.concatenate((shape[56:59], shape[65:68]))

    # Centro medio de cada conjunto de pontos.
    top_mean = top_lip.mean(axis=0)
    low_mean = low_lip.mean(axis=0)

    # Diferenca vertical (eixo Y) entre os centros dos labios.
    return float(abs(top_mean[1] - low_mean[1]))


def geometric_nod_pitch(shape: np.ndarray) -> float:
    """Pitch geometrico (graus) sensivel a inclinacao da cabeca para baixo.

    Sinais alinhados (todos sobem com cabeca baixa):
    - fracao olho->nariz / olho->queixo (queixo sobe na imagem);
    - aspecto do rosto (altura aparente cai);
    - deslocamento vertical do nariz vs linha dos olhos (em escala do rosto).

    Convencao: valores maiores = cabeca mais baixa.
    """
    left_eye = shape[36:42].mean(axis=0)
    right_eye = shape[42:48].mean(axis=0)
    eye_mid = (left_eye + right_eye) / 2.0
    brow_mid = ((shape[19] + shape[24]) / 2.0).astype(np.float64)
    nose = shape[30].astype(np.float64)
    chin = shape[8].astype(np.float64)

    eye_to_chin = float(chin[1] - eye_mid[1])
    face_h = float(chin[1] - brow_mid[1])
    eye_w = float(np.linalg.norm(right_eye - left_eye))
    if eye_to_chin < 1.0 or face_h < 1.0 or eye_w < 1.0:
        return 0.0

    # Neutro ~0.50. Cabeca baixa: queixo sobe -> fracao sobe.
    nose_frac = float(nose[1] - eye_mid[1]) / eye_to_chin
    pitch = (nose_frac - 0.50) * 220.0

    # Neutro ~1.20. Cabeca baixa comprime a altura do rosto.
    aspect = eye_to_chin / eye_w
    pitch += (1.20 - aspect) * 55.0

    # Nariz "caindo" em relacao aos olhos, normalizado pela largura facial.
    nose_drop = float(nose[1] - eye_mid[1]) / eye_w
    pitch += (nose_drop - 0.55) * 70.0

    return float(pitch)


def estimate_head_pose(
    shape: np.ndarray,
    frame_shape: Tuple[int, ...],
) -> Optional[Tuple[float, float, float, np.ndarray, np.ndarray, np.ndarray]]:
    """Estima pitch, yaw e roll (graus) a partir dos 68 landmarks.

    Combina solvePnP (yaw/roll/eixos) com pitch geometrico mais sensivel
    a inclinacao para baixo.
    Convencao usada neste projeto:
        pitch > 0  -> cabeca inclinada para baixo (sinal de sonolencia);
        yaw   != 0 -> cabeca virada para os lados;
        roll  != 0 -> cabeca tombada (orelha em direcao ao ombro).

    Retorna (pitch, yaw, roll, rotation_vector, translation_vector, camera_matrix)
    ou None se a estimativa falhar.
    """
    if shape is None or len(shape) < 68:
        return None

    image_points = np.array(
        [
            shape[30],  # ponta do nariz
            shape[8],   # queixo
            shape[36],  # canto esquerdo do olho esquerdo
            shape[45],  # canto direito do olho direito
            shape[48],  # canto esquerdo da boca
            shape[54],  # canto direito da boca
        ],
        dtype=np.float64,
    )

    height, width = frame_shape[:2]
    focal_length = float(width)
    center = (width / 2.0, height / 2.0)
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center[0]],
            [0.0, focal_length, center[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    ok, rotation_vector, translation_vector = cv2.solvePnP(
        _HEAD_MODEL_POINTS,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    # decomposeProjectionMatrix costuma ser mais estavel que RQDecomp3x3
    # para extrair Euler em head pose com camera aproximada.
    projection = np.hstack((rotation_matrix, translation_vector))
    _camera_out, _rot_out, _trans_out, _rotX, _rotY, _rotZ, euler = (
        cv2.decomposeProjectionMatrix(projection)
    )
    pitch_pnp = float(euler[0, 0])
    yaw = float(euler[1, 0])
    roll = float(euler[2, 0])

    # Normaliza para a faixa [-180, 180].
    pitch_pnp = ((pitch_pnp + 180.0) % 360.0) - 180.0
    yaw = ((yaw + 180.0) % 360.0) - 180.0
    roll = ((roll + 180.0) % 360.0) - 180.0

    # O modelo 3D padrao costuma gerar pitch ~±180 olhando para a camera.
    # Remapeia para ~0 de frente e inverte o sinal para a convencao:
    #   pitch > 0 -> cabeca inclinada para baixo.
    if pitch_pnp > 90.0:
        pitch_pnp -= 180.0
    elif pitch_pnp < -90.0:
        pitch_pnp += 180.0
    pitch_pnp = -pitch_pnp

    # Pitch final: geometria manda no ninar; PnP so estabiliza um pouco.
    pitch_geo = geometric_nod_pitch(shape)
    pitch = (0.80 * pitch_geo) + (0.20 * pitch_pnp)

    return pitch, yaw, roll, rotation_vector, translation_vector, camera_matrix


def draw_head_pose_axes(
    frame: np.ndarray,
    rotation_vector: np.ndarray,
    translation_vector: np.ndarray,
    camera_matrix: np.ndarray,
    axis_length: float = 50.0,
) -> None:
    """Desenha eixos 3D a partir da ponta do nariz (origem do modelo)."""
    axis_points = np.array(
        [
            (0.0, 0.0, 0.0),
            (axis_length, 0.0, 0.0),
            (0.0, axis_length, 0.0),
            (0.0, 0.0, axis_length),
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    projected, _ = cv2.projectPoints(
        axis_points,
        rotation_vector,
        translation_vector,
        camera_matrix,
        dist_coeffs,
    )
    origin = tuple(projected[0].ravel().astype(int))
    x_axis = tuple(projected[1].ravel().astype(int))
    y_axis = tuple(projected[2].ravel().astype(int))
    z_axis = tuple(projected[3].ravel().astype(int))

    cv2.line(frame, origin, x_axis, (0, 0, 255), 2)  # X vermelho
    cv2.line(frame, origin, y_axis, (0, 255, 0), 2)  # Y verde
    cv2.line(frame, origin, z_axis, (255, 0, 0), 2)  # Z azul
