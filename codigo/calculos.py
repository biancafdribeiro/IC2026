import numpy as np   # Biblioteca matemática — usada para álgebra linear e norma de vetores
import cv2           # Biblioteca de visão computacional — usada para projetar pontos 3D na imagem


# ═══════════════════════════════════════════════════════════════════
#  DICIONÁRIO DE MARCOS (landmarks relevantes do rosto)
# ═══════════════════════════════════════════════════════════════════
#
# O MediaPipe FaceMesh detecta 478 pontos (landmarks) no rosto, numerados de 0 a 477.
# Este dicionário mapeia nomes descritivos para os índices dos pontos relevantes
# para este projeto, facilitando a leitura do código no main.py.
#
# Os índices foram definidos em conjunto com o orientador da IC.
# Referência visual do mapa completo: https://mediapipe.dev/images/mobile/face_mesh_full_keypoints.png
#
MARCOS = {
    # Abertura vertical dos olhos — ponto de cima e de baixo de cada olho
    'OLHO_ESQ_CIMA':  159,   # Pálpebra superior do olho esquerdo
    'OLHO_ESQ_BAIXO': 145,   # Pálpebra inferior do olho esquerdo
    'OLHO_DIR_CIMA':  386,   # Pálpebra superior do olho direito
    'OLHO_DIR_BAIXO': 374,   # Pálpebra inferior do olho direito

    # Sobrancelhas — ponto central de cada sobrancelha
    'SOBRANCELHA_ESQ': 52,   # Centro da sobrancelha esquerda
    'SOBRANCELHA_DIR': 282,  # Centro da sobrancelha direita

    # Boca — cantos (largura) e lábios (altura)
    'BOCA_ESQ':  61,    # Canto esquerdo da boca
    'BOCA_DIR':  291,   # Canto direito da boca
    'BOCA_CIMA': 13,    # Centro do lábio superior
    'BOCA_BAIXO': 14,   # Centro do lábio inferior

    # Pupilas/íris — centro de cada íris (disponível com refine_face_landmarks=True)
    'PUPILA_ESQ': 468,  # Centro da íris esquerda
    'PUPILA_DIR': 473,  # Centro da íris direita

    # Pontos para o Head Pose (estimativa de orientação da cabeça)
    'NARIZ':          1,    # Ponta do nariz — ponto de referência central
    'QUEIXO':         199,  # Ponta do queixo
    'CANTO_OLHO_ESQ': 33,   # Canto externo do olho esquerdo
    'CANTO_OLHO_DIR': 263,  # Canto externo do olho direito

    # Referência de largura do rosto — usada para normalizar as distâncias
    # Esses dois pontos ficam nas laterais do rosto e sua distância representa
    # a "régua" do rosto — compensando variações de distância à câmera
    'LADO_ROSTO_ESQ': 234,  # Lateral esquerda do rosto (maçã do rosto)
    'LADO_ROSTO_DIR': 454,  # Lateral direita do rosto (maçã do rosto)
}


def calcular_distancia_normalizada(p1, p2, ref1, ref2):
    """
    Calcula a distância entre dois landmarks e normaliza pelo tamanho do rosto.

    Por que normalizar?
    Se o aluno está mais perto da câmera, todos os landmarks aparecem maiores
    na imagem — a distância entre os olhos seria maior, mas o olho não está
    mais aberto. A normalização divide a distância medida pela distância de
    referência (largura do rosto), tornando a métrica independente de quão
    perto ou longe o aluno está da câmera.

    Fórmula:
        resultado = distancia(p1, p2) / distancia(ref1, ref2)

    Exemplo prático:
        olho aberto = 0.12  → em qualquer distância da câmera
        olho fechado = 0.03 → em qualquer distância da câmera

    Parâmetros:
        p1, p2   : landmarks MediaPipe cujos pontos queremos medir
        ref1, ref2: landmarks das laterais do rosto (nossa "régua")

    Retorna:
        float com 5 casas decimais representando a razão normalizada
    """
    # np.linalg.norm calcula a norma euclidiana (distância em linha reta) entre dois pontos 2D
    # Usamos apenas X e Y — a profundidade (Z) não é confiável em câmeras 2D comuns
    dist_medida     = np.linalg.norm(np.array([p1.x, p1.y]) - np.array([p2.x, p2.y]))
    dist_referencia = np.linalg.norm(np.array([ref1.x, ref1.y]) - np.array([ref2.x, ref2.y]))

    # round(..., 5) limita a 5 casas decimais — precisão suficiente para análise facial
    return round(dist_medida / dist_referencia, 5)


def draw_head_pose_vector(img, rvec, tvec, camera_matrix):
    """
    Projeta um eixo 3D de referência na imagem para visualizar a orientação da cabeça.
    Chamada no main.py após o solvePnP para desenhar a seta azul de direção do nariz.

    Como funciona:
    Define 3 vetores no espaço 3D (eixos X, Y, Z) e usa projectPoints para calcular
    onde esses pontos aparecem na imagem 2D dada a rotação e translação estimadas.
    O eixo Z (terceiro ponto, comprimento 300) é o que representa a direção do nariz
    e é o único usado no main.py para desenhar a seta.

    Parâmetros:
        img           : frame atual (necessário para a função, mas não modificado aqui)
        rvec          : vetor de rotação estimado pelo solvePnP (como a cabeça está rotacionada)
        tvec          : vetor de translação estimado pelo solvePnP (onde a cabeça está no espaço)
        camera_matrix : matriz intrínseca da câmera (distância focal e centro óptico)

    Retorna:
        imgpts : array com as coordenadas 2D projetadas dos 3 eixos na imagem
    """
    # Define os 3 eixos em coordenadas 3D (em pixels/unidades arbitrárias)
    # Eixo X (largura): 100 unidades para a direita
    # Eixo Y (altura):  100 unidades para baixo
    # Eixo Z (profundidade): 300 unidades para fora — o mais longo, representa o "nariz"
    axis = np.float32([
        [100, 0,   0  ],   # Eixo X
        [0,   100, 0  ],   # Eixo Y
        [0,   0,   300]    # Eixo Z — direção do nariz
    ]).reshape(-1, 3)

    # projectPoints transforma os pontos 3D em coordenadas 2D na imagem
    # usando a rotação (rvec), translação (tvec) e a matriz da câmera
    # O segundo retorno (_) são os Jacobianos, não utilizados aqui
    imgpts, _ = cv2.projectPoints(axis, rvec, tvec, camera_matrix, None)

    return imgpts   # main.py usa imgpts[2] (eixo Z) para desenhar a seta do nariz


def fmt(v):
    """
    Formata um valor numérico para o padrão brasileiro de decimal.
    Substitui o ponto '.' pela vírgula ',' para compatibilidade com Excel brasileiro.

    Por que isso é necessário?
    O Python gera números com ponto decimal (ex: 0.12345).
    O Excel no Brasil usa vírgula como separador decimal (ex: 0,12345).
    Sem essa conversão, o Excel interpretaria '0.12345' como texto,
    não como número, impossibilitando análises estatísticas na planilha.

    Exemplo:
        fmt(0.12345) → '0,12345'
        fmt(1.0)     → '1,0'
    """
    return str(v).replace('.', ',')