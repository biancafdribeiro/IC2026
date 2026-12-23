import cv2
import mediapipe as mp
from collections import deque
import numpy as np

mp_drawing   = mp.solutions.drawing_utils
mp_holistic  = mp.solutions.holistic
mp_face_mesh = mp.solutions.face_mesh


# ═══════════════════════════════════════════════════════════════════
#  PALETA DE CORES POR EMOÇÃO (formato BGR)
# ═══════════════════════════════════════════════════════════════════
CORES = {
    "tedio":    (255, 180,  50),
    "confusao": ( 80, 120, 255),
    "sono":     (180,  60, 255),
    "surpresa": (  0, 255, 255),
}

# ═══════════════════════════════════════════════════════════════════
#  CONFIGURAÇÕES
# ═══════════════════════════════════════════════════════════════════
HISTORICO_MAX = 120   # ~4 segundos a 30fps
JANELA_SUAV   = 15    # frames para média móvel
YAW_LIMITE    = 20    # graus — além disso, confusão é suspensa

LIMIAR_SURP_SOB   = 0.015   # sobrancelha subindo (AU 1+2)
LIMIAR_SURP_OLHO  = 0.005   # olho arregalando (AU 5)
LIMIAR_SURP_BOCA  = 0.03    # boca abrindo (AU 26/27)

historico = {e: deque([0.0] * HISTORICO_MAX, maxlen=HISTORICO_MAX) for e in CORES}

_buf_boca_h = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)
_buf_boca_w = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)
_buf_sob    = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)
_buf_olho   = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)


# ═══════════════════════════════════════════════════════════════════
#  UTILITÁRIO — fundo semi-transparente por ROI
#  Trabalha só na região do painel, sem copiar o frame inteiro.
#  Isso substitui o padrão frame.copy() + addWeighted que estava
#  sendo chamado quatro vezes por frame e pesava no hardware.
# ═══════════════════════════════════════════════════════════════════
def _painel_fundo(frame_bgr, x0, y0, x1, y1, alpha=0.65):
    h, w = frame_bgr.shape[:2]
    y0c, y1c = max(0, y0), min(h, y1)
    x0c, x1c = max(0, x0), min(w, x1)
    if y0c >= y1c or x0c >= x1c:
        return
    roi   = frame_bgr[y0c:y1c, x0c:x1c]
    escuro = np.full_like(roi, 15)
    frame_bgr[y0c:y1c, x0c:x1c] = cv2.addWeighted(escuro, alpha, roi, 1 - alpha, 0)


# ═══════════════════════════════════════════════════════════════════
#  1. BARRA DE CALIBRAÇÃO
# ═══════════════════════════════════════════════════════════════════
def desenhar_barra_calibracao(frame_bgr, tempo_atual, tempo_total):
    h, w = frame_bgr.shape[:2]
    prog = min(int((tempo_atual / tempo_total) * 100), 100)
    x0, x1, y0, y1 = w // 4, 3 * w // 4, 50, 75

    _painel_fundo(frame_bgr, x0 - 10, 30, x1 + 10, 130)
    cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), (60, 60, 60), -1)
    fill = x0 + int((prog / 100) * (x1 - x0))
    cv2.rectangle(frame_bgr, (x0, y0), (fill, y1), (0, 220, 100), -1)
    texto = f"CALIBRANDO NEUTRO: {prog}%"
    (tw, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(frame_bgr, texto, ((w - tw) // 2, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


# ═══════════════════════════════════════════════════════════════════
#  2. DETECÇÃO DE EMOÇÕES + PAINEL DIREITO
# ═══════════════════════════════════════════════════════════════════
def exibir_desvios(frame_bgr, mouth_h, pz_mouth_h, mouth_w, pz_mouth_w,
                   brow_esq, pz_brow_esq, eye_esq, pz_eye_esq, yaw=0.0):
    """
    Calcula desvios em relação ao ponto zero, suaviza com média móvel,
    aplica as regras baseadas no FACS e desenha o painel de confiança.
    Retorna a emoção dominante para destacar a região correta no rosto.
    """

    # ── Desvio bruto e suavização ────────────────────────────────
    _buf_boca_h.append(mouth_h - pz_mouth_h)
    _buf_boca_w.append(mouth_w - pz_mouth_w)
    _buf_sob.append(brow_esq   - pz_brow_esq)
    _buf_olho.append(eye_esq   - pz_eye_esq)

    dev_boca_h = float(np.mean(_buf_boca_h))
    dev_boca_w = float(np.mean(_buf_boca_w))
    dev_sob    = float(np.mean(_buf_sob))
    dev_olho   = float(np.mean(_buf_olho))

    # ── Sinais auxiliares, cada um ligado a uma AU do FACS ──────
    sorriso    = dev_boca_w > 0.03   # AU 12: cantos da boca sobem e se afastam
    boca_abre  = dev_boca_h > 0.05   # AU 26/27: queda da mandíbula
    olho_fecha = dev_olho < -0.015   # AU 43/41: pálpebra superior desce
    olho_abre  = dev_olho > 0.005    # AU 5: pálpebra superior sobe
    sobe_sob   = dev_sob > 0.015     # AU 1+2: sobrancelhas levantam
    desce_sob  = dev_sob < -0.01     # AU 4: sobrancelhas abaixam

    conf_sono, conf_tedio, conf_confusao, conf_surpresa = 0.0, 0.0, 0.0, 0.0

    # SURPRESA — protótipo AU 1+2+5 + AU 26/27, sem sorriso
    surpresa_ativa = sobe_sob and olho_abre and boca_abre and not sorriso
    if surpresa_ativa:
        conf_surpresa = min(
            (dev_sob    - 0.015) / 0.05,
            (dev_olho   - 0.005) / 0.02,
            (dev_boca_h - 0.05)  / 0.03,
            1.0
        )

    # SONO — AU 43/41 (olho fechando). Não conta com sorriso,
    # porque AU 6/12 também estreitam o olho
    if olho_fecha and not sorriso and not surpresa_ativa:
        conf_sono = min((-dev_olho - 0.015) / 0.10, 1.0)

    # BOCEJO — AU 26/27 sem sorriso e sem olho abrindo (senão é surpresa)
    if boca_abre and not sorriso and not olho_abre:
        conf_sono = max(conf_sono, 0.8)

    # TÉDIO — suspiro (boca levemente aberta, sem sorriso) ou pálpebra pesada
    if 0.015 < dev_boca_h <= 0.05 and not sorriso:
        conf_tedio = max(conf_tedio, min((dev_boca_h - 0.015) / 0.035, 1.0))
    if -0.015 <= dev_olho < -0.005 and not surpresa_ativa:
        conf_tedio = max(conf_tedio, min((-dev_olho - 0.005) / 0.010, 1.0))

    # CONFUSÃO — AU 4 (sobrancelha abaixada). Atenuada conforme a cabeça vira
    if desce_sob and not surpresa_ativa:
        conf_confusao = min((-dev_sob - 0.01) / 0.05, 1.0)
        fator_yaw = max(0.0, 1.0 - max(0.0, abs(yaw) - 10) / 20.0)  # 1 até 10°, 0 em 30°
        conf_confusao *= fator_yaw

    # Aviso visual: cabeça além do limite (a regra agora é atenuada, não cortada)
    cabeca_virada = abs(yaw) > YAW_LIMITE

    # ── Histórico do gráfico (sem neutro) ────────────────────────
    historico["tedio"].append(conf_tedio)
    historico["confusao"].append(conf_confusao)
    historico["sono"].append(conf_sono)
    historico["surpresa"].append(conf_surpresa)

    # ── Painel de confiança ──────────────────────────────────────
    _desenhar_painel_confianca(
        frame_bgr, conf_tedio, conf_confusao, conf_sono, conf_surpresa,
       cabeca_virada
    )

    # ── Emoção dominante ─────────────────────────────────────────
    candidatos = {
        "tedio": conf_tedio, "confusao": conf_confusao,
        "sono":  conf_sono,  "surpresa": conf_surpresa
    }
    melhor = max(candidatos, key=candidatos.get)
    return melhor if candidatos[melhor] > 0.2 else "neutro"

def corrigir_angulos_cabeca(pitch, roll):
    """
    Desloca pitch e roll para que a posição neutra fique perto de 0°.
    Pitch: o neutro fica perto de ±180° (convenção do solvePnP); o deslocamento
           elimina o salto na fronteira.
    Roll: remove a solução 'de cabeça para baixo' devolvida pelo solvePnP.
    """
    pitch_c = pitch + 180 if pitch < 0 else pitch - 180
    roll_c  = roll - 180 if roll > 90 else (roll + 180 if roll < -90 else roll)
    return pitch_c, roll_c


def _desenhar_painel_confianca(frame_bgr, conf_tedio, conf_confusao,
                                conf_sono, conf_surpresa,
                                cabeca_virada=False):
    """
    Painel de barras no canto superior direito.
    Inclui neutro e aviso laranja quando a confusão está suspensa.
    """
    h, w = frame_bgr.shape[:2]
    x_painel = w - 240

    itens = [
        ("Tedio",    "tedio",    conf_tedio),
        ("Confusao", "confusao", conf_confusao),
        ("Sono",     "sono",     conf_sono),
        ("Surpresa", "surpresa", conf_surpresa),
    ]

    # Altura do painel — cresce uma linha quando o aviso está ativo
    extra_aviso  = 20 if cabeca_virada else 0
    altura_painel = len(itens) * 50 + 15 + extra_aviso
    _painel_fundo(frame_bgr, x_painel - 10, 10, w - 10, 10 + altura_painel)

    for i, (label, emocao, conf) in enumerate(itens):
        y_base = 35 + i * 50
        cor    = CORES[emocao]

        cv2.putText(frame_bgr, label, (x_painel, y_base),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1)

        bx0, bx1 = x_painel, w - 15
        by0, by1 = y_base + 8, y_base + 24
        cv2.rectangle(frame_bgr, (bx0, by0), (bx1, by1), (50, 50, 50), -1)

        fill_x = bx0 + int(conf * (bx1 - bx0))
        cv2.rectangle(frame_bgr, (bx0, by0), (fill_x, by1), cor, -1)

        cv2.putText(frame_bgr, f"{int(conf * 100)}%", (bx0, by1 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, cor, 1)

    # Aviso de cabeça virada abaixo das barras
    if cabeca_virada:
        y_aviso = 35 + len(itens) * 50 + 5
        cv2.putText(frame_bgr, "Cab. virada: conf. suspensa",
                    (x_painel, y_aviso),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1)


# ═══════════════════════════════════════════════════════════════════
#  3. PAINEL ESQUERDO — dados em tempo real
#     Yaw fica laranja quando ultrapassa o limite, facilitando
#     a correlação visual entre cabeça virada e confusão suspensa.
# ═══════════════════════════════════════════════════════════════════
def desenhar_painel_dados(frame_bgr, p_esq_x, p_esq_y, p_dir_x, p_dir_y,
                          eye_esq, eye_dir, brow_esq, brow_dir,
                          mouth_w, mouth_h,
                          pupil_ex, pupil_ey, pupil_dx, pupil_dy,
                          pitch, yaw, roll):

    COR_LABEL  = (180, 180, 180)
    COR_VALOR  = (220, 220, 220)
    COR_GRUPO  = (100, 100, 100)
    COR_ALERTA = (0, 165, 255)   # laranja — Yaw acima do limite

    cor_yaw = COR_ALERTA if abs(yaw) > YAW_LIMITE else COR_LABEL

    linhas = [
        ("-- Ombros --",       None,               COR_GRUPO),
        ("OmbroEsq X",         f"{p_esq_x:.4f}",  COR_LABEL),
        ("OmbroEsq Y",         f"{p_esq_y:.4f}",  COR_LABEL),
        ("OmbroDir X",         f"{p_dir_x:.4f}",  COR_LABEL),
        ("OmbroDir Y",         f"{p_dir_y:.4f}",  COR_LABEL),
        ("-- Olhos --",        None,               COR_GRUPO),
        ("Eye Ratio Esq",      f"{eye_esq:.4f}",  COR_LABEL),
        ("Eye Ratio Dir",      f"{eye_dir:.4f}",  COR_LABEL),
        ("-- Sobrancelhas --", None,               COR_GRUPO),
        ("Brow Ratio Esq",     f"{brow_esq:.4f}", COR_LABEL),
        ("Brow Ratio Dir",     f"{brow_dir:.4f}", COR_LABEL),
        ("-- Boca --",         None,               COR_GRUPO),
        ("Mouth Ratio W",      f"{mouth_w:.4f}",  COR_LABEL),
        ("Mouth Ratio H",      f"{mouth_h:.4f}",  COR_LABEL),
        ("-- Pupilas --",      None,               COR_GRUPO),
        ("Pupil X Esq",        f"{pupil_ex:.4f}", COR_LABEL),
        ("Pupil Y Esq",        f"{pupil_ey:.4f}", COR_LABEL),
        ("-- Head Pose --",    None,               COR_GRUPO),
        ("Pitch",              f"{pitch:.2f}",    COR_LABEL),
        ("Yaw",                f"{yaw:.2f}",      cor_yaw),   # laranja se virada
        ("Roll",               f"{roll:.2f}",     COR_LABEL),
    ]

    espaco   = 16
    mx       = 10
    inicio_y = 60
    largura  = 180

    _painel_fundo(frame_bgr, mx - 5, inicio_y - 15,
                  mx + largura, inicio_y + len(linhas) * espaco + 5)

    for i, (label, valor, cor) in enumerate(linhas):
        y = inicio_y + i * espaco
        cv2.putText(frame_bgr, label, (mx, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, cor, 1)
        if valor is not None:
            cv2.putText(frame_bgr, valor, (mx + 110, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, COR_VALOR, 1)


# ═══════════════════════════════════════════════════════════════════
#  4. GRÁFICO DE HISTÓRICO
#     Agora inclui neutro na linha do gráfico e na legenda.
#     Legenda com 5 itens em 52px cada cabe nos 260px do gráfico.
# ═══════════════════════════════════════════════════════════════════
def desenhar_historico(frame_bgr):
    h, w = frame_bgr.shape[:2]
    gw, gh = 260, 100
    gx, gy = 10, h - gh - 40

    _painel_fundo(frame_bgr, gx, gy - 20, gx + gw, gy + gh + 25)

    cv2.putText(frame_bgr, "Historico de Emocoes", (gx, gy - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    n = HISTORICO_MAX
    for emocao in ["tedio", "confusao", "sono", "surpresa"]:
        dados_plot = list(historico[emocao])
        cor = CORES[emocao]
        pts = [
            (gx + int(j * gw / n),
             gy + gh - int(v * gh))
            for j, v in enumerate(dados_plot)
        ]
        for j in range(1, len(pts)):
            cv2.line(frame_bgr, pts[j - 1], pts[j], cor, 1)

    cv2.line(frame_bgr, (gx, gy + gh), (gx + gw, gy + gh), (80, 80, 80), 1)
    cv2.line(frame_bgr, (gx, gy),      (gx + gw, gy),      (50, 50, 50), 1)

    # Legenda — 5 itens × 52px = 260px (encaixa exato na largura do gráfico)
    for i, emocao in enumerate(["tedio", "confusao", "sono", "surpresa"]):
        lx = gx + i * 52
        ly = gy + gh + 18
        cv2.rectangle(frame_bgr, (lx, ly - 8), (lx + 10, ly), CORES[emocao], -1)
        cv2.putText(frame_bgr, emocao[:4].capitalize(), (lx + 14, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, CORES[emocao], 1)


# ═══════════════════════════════════════════════════════════════════
#  5. ROSTO — com polylines no contorno (mais rápido que loop de linhas)
# ═══════════════════════════════════════════════════════════════════
def desenhar_rosto_manual(frame_bgr, landmarks, width, height, emocao_ativa="neutro"):
    def ligar_pontos(conexoes, cor, espessura=1):
        for p1, p2 in conexoes:
            x1, y1 = int(landmarks[p1].x * width),  int(landmarks[p1].y * height)
            x2, y2 = int(landmarks[p2].x * width),  int(landmarks[p2].y * height)
            cv2.line(frame_bgr, (x1, y1), (x2, y2), cor, espessura)

    COR_BASE     = (160, 160, 160)
    COR_DESTAQUE = CORES.get(emocao_ativa, COR_BASE)

    # Contorno do rosto com polylines — uma única chamada em vez de loop
    contorno = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
    pts = np.array(
        [[int(landmarks[i].x * width), int(landmarks[i].y * height)] for i in contorno],
        dtype=np.int32
    )
    cv2.polylines(frame_bgr, [pts], False, COR_BASE, 1, cv2.LINE_AA)

    # Olhos — destacados em sono e surpresa
    cor_olho = COR_DESTAQUE if emocao_ativa in ["sono", "surpresa"] else COR_BASE
    esp_olho = 2            if emocao_ativa in ["sono", "surpresa"] else 1
    ligar_pontos(mp_face_mesh.FACEMESH_LEFT_EYE,  cor_olho, esp_olho)
    ligar_pontos(mp_face_mesh.FACEMESH_RIGHT_EYE, cor_olho, esp_olho)

    def desenhar_iris(indices, cor):
        xs = [landmarks[i].x * width  for i in indices]
        ys = [landmarks[i].y * height for i in indices]
        cx, cy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))
        raio = 4 if emocao_ativa in ["sono", "surpresa"] else 2
        cv2.circle(frame_bgr, (cx, cy), raio, cor, -1)

    desenhar_iris([468, 469, 470, 471], cor_olho)
    desenhar_iris([473, 474, 475, 476], cor_olho)

    # Sobrancelhas — destacadas em confusão e surpresa
    cor_sob = COR_DESTAQUE if emocao_ativa in ["confusao", "surpresa"] else COR_BASE
    esp_sob = 2            if emocao_ativa in ["confusao", "surpresa"] else 1
    ligar_pontos(mp_face_mesh.FACEMESH_LEFT_EYEBROW,  cor_sob, esp_sob)
    ligar_pontos(mp_face_mesh.FACEMESH_RIGHT_EYEBROW, cor_sob, esp_sob)

    # Boca — destacada em tédio e sono
    cor_boca = COR_DESTAQUE if emocao_ativa in ["tedio", "sono"] else COR_BASE
    esp_boca = 3            if emocao_ativa in ["tedio", "sono"] else 1
    ligar_pontos(mp_face_mesh.FACEMESH_LIPS, cor_boca, esp_boca)

    # Nariz e queixo — sempre no tom base
    triangulos = [
        (1, 4), (1, 19), (1, 275), (4, 19), (4, 275),
        (152, 148), (152, 377), (148, 176), (377, 400)
    ]
    ligar_pontos(triangulos, COR_BASE, 1)


# ═══════════════════════════════════════════════════════════════════
#  6. CORPO — só visual, sem inferência
# ═══════════════════════════════════════════════════════════════════
def desenhar_corpo_limpo(frame_bgr, pose_landmarks, width, height):
    p = pose_landmarks.landmark
    for i in range(11, 33):
        lm = p[i]
        if lm.visibility > 0.5:
            cx, cy = int(lm.x * width), int(lm.y * height)
            cv2.circle(frame_bgr, (cx, cy), 3, (0, 0, 200), -1)
    for conexao in mp_holistic.POSE_CONNECTIONS:
        pt1, pt2 = conexao
        if pt1 > 10 and pt2 > 10:
            lm1, lm2 = p[pt1], p[pt2]
            if lm1.visibility > 0.5 and lm2.visibility > 0.5:
                cx1, cy1 = int(lm1.x * width),  int(lm1.y * height)
                cx2, cy2 = int(lm2.x * width),  int(lm2.y * height)
                cv2.line(frame_bgr, (cx1, cy1), (cx2, cy2), (200, 200, 200), 1)


# ═══════════════════════════════════════════════════════════════════
#  7. MÃOS
# ═══════════════════════════════════════════════════════════════════
def desenhar_maos(frame_bgr, left_hand_landmarks, right_hand_landmarks):
    estilo_conexao = mp_drawing.DrawingSpec(color=(200, 200, 200), thickness=1, circle_radius=2)
    estilo_ponto   = mp_drawing.DrawingSpec(color=(0, 0, 200),     thickness=1, circle_radius=2)
    if left_hand_landmarks:
        mp_drawing.draw_landmarks(frame_bgr, left_hand_landmarks,
                                  mp_holistic.HAND_CONNECTIONS,
                                  estilo_ponto, estilo_conexao)
    if right_hand_landmarks:
        mp_drawing.draw_landmarks(frame_bgr, right_hand_landmarks,
                                  mp_holistic.HAND_CONNECTIONS,
                                  estilo_ponto, estilo_conexao)


# ═══════════════════════════════════════════════════════════════════
#  8. SETA DE DIREÇÃO DA CABEÇA
#     Verde quando dentro do limite, laranja quando além de YAW_LIMITE.
#     Yaw e pitch são normalizados para [-180, 180] antes do cálculo,
#     reduzindo os saltos de sinal gerados pelo solvePnP.
#     Chamada no main.py após o bloco do Head Pose, substituindo o
#     cv2.line inline que estava lá antes.
# ═══════════════════════════════════════════════════════════════════
def desenhar_direcao_cabeca(frame_bgr, landmarks, width, height, yaw, pitch, comp=80):
    nariz = landmarks[1]
    x0 = int(nariz.x * width)
    y0 = int(nariz.y * height)

    pitch_c, _ = corrigir_angulos_cabeca(pitch, 0.0)

    dx = int(comp * np.sin(np.radians(yaw)))
    dy = int(-comp * np.sin(np.radians(pitch_c)))

    cor = (0, 165, 255) if abs(yaw) > YAW_LIMITE else (0, 255, 0)
    cv2.arrowedLine(frame_bgr, (x0, y0), (x0 + dx, y0 + dy), cor, 2, tipLength=0.3)