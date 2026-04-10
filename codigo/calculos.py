import numpy as np
import cv2

# Dicionário do Orientador
MARCOS = {
    'OLHO_ESQ_CIMA': 159, 'OLHO_ESQ_BAIXO': 145,
    'OLHO_DIR_CIMA': 386, 'OLHO_DIR_BAIXO': 374,
    'SOBRANCELHA_ESQ': 52, 'SOBRANCELHA_DIR': 282,
    'BOCA_ESQ': 61, 'BOCA_DIR': 291,
    'BOCA_CIMA': 13, 'BOCA_BAIXO': 14,
    'PUPILA_ESQ': 468, 'PUPILA_DIR': 473,
    'NARIZ': 1, 'QUEIXO': 199,
    'CANTO_OLHO_ESQ': 33, 'CANTO_OLHO_DIR': 263,
    'LADO_ROSTO_ESQ': 234, 'LADO_ROSTO_DIR': 454
}

def calcular_distancia_normalizada(p1, p2, ref1, ref2):
    dist_medida = np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))
    dist_referencia = np.linalg.norm(np.array([ref1.x, ref1.y]) - np.array([ref2.x, ref2.y]))
    return round(dist_medida / dist_referencia, 5)

def draw_head_pose_vector(img, rvec, tvec, camera_matrix):
    axis = np.float32([[100, 0, 0], [0, 100, 0], [0, 0, 300]]).reshape(-1, 3)
    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, camera_matrix, None)
    return imgpts

def fmt(v):
    return str(v).replace('.', ',')