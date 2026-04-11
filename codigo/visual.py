import cv2                      # Biblioteca de visão computacional — desenha na tela, cria painéis, escreve textos
import mediapipe as mp           # Framework do Google — fornece os mapas de conexão do rosto, mãos e corpo
from collections import deque    # Fila de tamanho fixo — quando um valor novo entra, o mais antigo sai automaticamente
import numpy as np               # Biblioteca matemática — usada para calcular médias dos buffers de suavização

# Utilitários do MediaPipe para desenhar landmarks e acessar os mapas de conexão
mp_drawing  = mp.solutions.drawing_utils   # Funções prontas de desenho do MediaPipe
mp_holistic = mp.solutions.holistic        # Mapa de conexões do corpo e mãos (POSE_CONNECTIONS, HAND_CONNECTIONS)
mp_face_mesh = mp.solutions.face_mesh     # Mapa de conexões do rosto (FACEMESH_LEFT_EYE, FACEMESH_LIPS, etc.)


# ═══════════════════════════════════════════════════════════════════
#  PALETA DE CORES POR EMOÇÃO (formato BGR — padrão do OpenCV)
#  Nota: OpenCV usa BGR (Azul, Verde, Vermelho), não RGB
# ═══════════════════════════════════════════════════════════════════
CORES = {
    "neutro":   (200, 200, 200),   # Cinza claro
    "tedio":    (255, 180,  50),   # Laranja
    "confusao": ( 80, 120, 255),   # Azul médio
    "sono":     (180,  60, 255),   # Roxo
    "surpresa": (  0, 255, 255),   # Amarelo
}


# ═══════════════════════════════════════════════════════════════════
#  CONFIGURAÇÕES DE HISTÓRICO E SUAVIZAÇÃO
# ═══════════════════════════════════════════════════════════════════

HISTORICO_MAX = 120   # Quantidade de frames exibidos no gráfico (~4 segundos a 30fps)
JANELA_SUAV   = 15    # Tamanho da janela de suavização — aumentar deixa mais suave porém mais lento

# Dicionário com um deque por emoção para alimentar o gráfico histórico.
# Cada deque começa cheio de zeros e vai sendo preenchido frame a frame.
historico = {e: deque([0.0] * HISTORICO_MAX, maxlen=HISTORICO_MAX) for e in CORES}

# Buffers de suavização — um deque por métrica facial.
# A cada frame, o valor bruto é empurrado no buffer e a MÉDIA dos últimos
# JANELA_SUAV frames é usada no lugar do valor instantâneo.
# Isso elimina o "tremido" causado por ruído do MediaPipe entre frames.
_buf_boca_h = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)  # Desvio da altura da boca
_buf_boca_w = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)  # Desvio da largura da boca
_buf_sob    = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)  # Desvio da sobrancelha esquerda
_buf_olho   = deque([0.0] * JANELA_SUAV, maxlen=JANELA_SUAV)  # Desvio da abertura do olho esquerdo

_alerta_frame = {}  # Dicionário que controla por quantos frames cada alerta ainda deve piscar


# ═══════════════════════════════════════════════════════════════════
#  1. BARRA DE CALIBRAÇÃO
# ═══════════════════════════════════════════════════════════════════

def desenhar_barra_calibracao(frame_bgr, tempo_atual, tempo_total):
    """
    Exibe uma barra de progresso centralizada durante os 10 segundos de calibração.
    Chamada a cada frame enquanto o aluno está sendo calibrado.
    """
    h, w = frame_bgr.shape[:2]  # Pega as dimensões do frame para centralizar os elementos

    # Calcula o progresso de 0 a 100%, limitando em 100% com min()
    prog = min(int((tempo_atual / tempo_total) * 100), 100)

    # Define as coordenadas da barra: vai de 1/4 a 3/4 da largura da tela
    x0, x1, y0, y1 = w // 4, 3 * w // 4, 50, 75

    # Técnica de transparência: copia o frame, desenha um retângulo sólido escuro na cópia,
    # e mistura com o frame original usando addWeighted (0.6 = 60% da cópia escura)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x0 - 10, 30), (x1 + 10, 130), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame_bgr, 0.4, 0, frame_bgr)

    # Trilho cinza escuro da barra (fundo)
    cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), (60, 60, 60), -1)

    # Preenchimento verde proporcional ao progresso
    fill = x0 + int((prog / 100) * (x1 - x0))
    cv2.rectangle(frame_bgr, (x0, y0), (fill, y1), (0, 220, 100), -1)

    # Texto centralizado abaixo da barra
    texto = f"CALIBRANDO NEUTRO: {prog}%"
    (tw, _), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv2.putText(frame_bgr, texto, ((w - tw) // 2, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


# ═══════════════════════════════════════════════════════════════════
#  2. DETECÇÃO DE EMOÇÕES + PAINEL DIREITO
# ═══════════════════════════════════════════════════════════════════

def exibir_desvios(frame_bgr, mouth_h, pz_mouth_h, mouth_w, pz_mouth_w,
                   brow_esq, pz_brow_esq, eye_esq, pz_eye_esq):
    """
    Função principal de detecção de emoções. Recebe os valores atuais do rosto
    e os valores do ponto zero (calibração), calcula os desvios suavizados,
    aplica as regras de detecção e desenha o painel direito.
    Retorna a string da emoção dominante para colorir o rosto.

    LIMITAÇÃO CONHECIDA:
    - Sorriso pode ser confundido com sono: as bochechas sobem ao sorrir
      e empurram o olho para cima, fazendo parecer que está fechando.
    - Virar a cabeça pode ser confundido com confusão: a sobrancelha
      parece descer por perspectiva, sem ser uma expressão real.
      Correção futura: passar o ângulo 'yaw' do Head Pose para ignorar
      detecções quando a cabeça está muito virada de lado.
    """

    # ── PASSO 1: Calcula desvio bruto (valor atual - valor neutro calibrado) ──
    # Positivo = acima do neutro | Negativo = abaixo do neutro
    _buf_boca_h.append(mouth_h - pz_mouth_h)   # >0: boca mais aberta verticalmente
    _buf_boca_w.append(mouth_w - pz_mouth_w)   # >0: boca mais larga (sorriso)
    _buf_sob.append(brow_esq   - pz_brow_esq)  # >0: sobrancelha subiu | <0: desceu (franze)
    _buf_olho.append(eye_esq   - pz_eye_esq)   # >0: olho mais aberto  | <0: fechando

    # ── PASSO 2: Média móvel — suaviza o valor usando os últimos JANELA_SUAV frames ──
    # Em vez de usar o valor de 1 frame (ruidoso), usa a média de 15 frames
    dev_boca_h = float(np.mean(_buf_boca_h))
    dev_boca_w = float(np.mean(_buf_boca_w))
    dev_sob    = float(np.mean(_buf_sob))
    dev_olho   = float(np.mean(_buf_olho))

    # Sorriso = boca esticando para os lados (largura aumenta)
    # Usado para NÃO confundir abertura de boca por sorriso com tédio/bocejo
    eh_sorriso = dev_boca_w > 0.03

    # ── PASSO 3: Regras de detecção de cada emoção ──────────────────
    conf_sono, conf_tedio, conf_confusao, conf_surpresa = 0.0, 0.0, 0.0, 0.0

    # SONO: olhos fechando OU bocejo muito forte
    # BUG CONHECIDO: sorriso também fecha levemente o olho por causa das bochechas,
    # podendo ativar essa regra erroneamente
    if dev_olho < -0.015:
        # Quanto mais o olho fecha além do limiar, maior a confiança
        # Normalizado por 0.10: se fechar 0.10 além do limiar = 100%
        conf_sono += min((-dev_olho - 0.015) / 0.10, 1.0)
    if dev_boca_h > 0.08:
        # Bocejo grande (boca muito aberta) também sinaliza sono
        conf_sono += 0.8
    conf_sono = min(conf_sono, 1.0)  # Limita em 100% para não ultrapassar

    # TÉDIO: boca levemente aberta (suspiro), sem sorrir e sem ser bocejo
    # Faixa: entre 0.02 e 0.08 de abertura — abaixo disso é neutro, acima é bocejo/sono
    if 0.02 < dev_boca_h <= 0.08 and not eh_sorriso:
        conf_tedio = min((dev_boca_h - 0.02) / 0.06, 1.0)

    # CONFUSÃO: sobrancelha franzida para BAIXO (desvio negativo)
    # BUG CONHECIDO: virar a cabeça de lado faz a sobrancelha parecer descer
    # por efeito de perspectiva, ativando essa regra sem expressão real
    if dev_sob < -0.01:
        conf_confusao = min((-dev_sob - 0.01) / 0.05, 1.0)

    # SURPRESA: sobrancelha subindo E olho abrindo ao mesmo tempo
    # Requer os dois sinais juntos para reduzir falsos positivos
    if dev_sob > 0.015 and dev_olho > 0.005:
        conf_surpresa = min((dev_sob - 0.015) / 0.05, 1.0)

    # ── PASSO 4: Atualiza o histórico do gráfico ────────────────────
    historico["tedio"].append(conf_tedio)
    historico["confusao"].append(conf_confusao)
    historico["sono"].append(conf_sono)
    historico["surpresa"].append(conf_surpresa)
    # Neutro = o que sobra depois de todas as emoções, mínimo zero
    historico["neutro"].append(max(0.0, 1.0 - conf_tedio - conf_confusao - conf_sono - conf_surpresa))

    # ── PASSO 5: Desenha o painel de barras no lado direito ─────────
    _desenhar_painel_confianca(frame_bgr, conf_tedio, conf_confusao, conf_sono, conf_surpresa)

    # ── PASSO 6: Decide e retorna a emoção dominante ─────────────────
    # Pega a emoção com maior confiança; se nenhuma passar de 20%, retorna neutro
    candidatos = {"tedio": conf_tedio, "confusao": conf_confusao, "sono": conf_sono, "surpresa": conf_surpresa}
    melhor = max(candidatos, key=candidatos.get)
    return melhor if candidatos[melhor] > 0.2 else "neutro"


def _desenhar_painel_confianca(frame_bgr, conf_tedio, conf_confusao, conf_sono, conf_surpresa):
    """
    Desenha o painel de barras de confiança no canto superior direito.
    Cada emoção tem: label colorido + barra proporcional + percentual.
    """
    h, w = frame_bgr.shape[:2]
    x_painel = w - 240   # Posição X do painel: 240px da borda direita

    itens = [
        ("Tedio",    "tedio",    conf_tedio),
        ("Confusao", "confusao", conf_confusao),
        ("Sono",     "sono",     conf_sono),
        ("Surpresa", "surpresa", conf_surpresa),
    ]

    # Fundo semi-transparente atrás do painel (mesma técnica da barra de calibração)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x_painel - 10, 10), (w - 10, 10 + len(itens) * 50 + 15), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)

    for i, (label, emocao, conf) in enumerate(itens):
        y_base = 35 + i * 50   # Posição Y de cada emoção, espaçadas de 50px
        cor    = CORES[emocao]

        # Nome da emoção na cor correspondente
        cv2.putText(frame_bgr, label, (x_painel, y_base), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1)

        # Trilho cinza escuro da barra (fundo)
        bx0, bx1 = x_painel, w - 15
        by0, by1 = y_base + 8, y_base + 24
        cv2.rectangle(frame_bgr, (bx0, by0), (bx1, by1), (50, 50, 50), -1)

        # Preenchimento colorido proporcional à confiança (0.0 a 1.0)
        fill_x = bx0 + int(conf * (bx1 - bx0))
        cv2.rectangle(frame_bgr, (bx0, by0), (fill_x, by1), cor, -1)

        # Percentual numérico abaixo da barra
        cv2.putText(frame_bgr, f"{int(conf * 100)}%", (bx0, by1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, cor, 1)


# ═══════════════════════════════════════════════════════════════════
#  3. PAINEL ESQUERDO — dados em tempo real (espelho do CSV)
# ═══════════════════════════════════════════════════════════════════

def desenhar_painel_dados(frame_bgr, p_esq_x, p_esq_y, p_dir_x, p_dir_y,
                          eye_esq, eye_dir, brow_esq, brow_dir,
                          mouth_w, mouth_h,
                          pupil_ex, pupil_ey, pupil_dx, pupil_dy,
                          pitch, yaw, roll):
    """
    Exibe no lado esquerdo todos os valores que estão sendo gravados no CSV,
    organizados em seções com fundo semi-transparente.
    Útil para monitorar em tempo real o que está sendo coletado.
    """
    COR_LABEL = (180, 180, 180)  # Cinza claro — labels das métricas
    COR_VALOR = (220, 220, 220)  # Branco suave — valores numéricos
    COR_GRUPO = (100, 100, 100)  # Cinza escuro — separadores de seção

    # Lista de tuplas: (texto do label, valor formatado ou None, cor)
    # Quando valor=None é uma linha de seção — só exibe o label, sem número
    linhas = [
        ("-- Ombros --",      None,               COR_GRUPO),
        ("OmbroEsq X",        f"{p_esq_x:.4f}",  COR_LABEL),
        ("OmbroEsq Y",        f"{p_esq_y:.4f}",  COR_LABEL),
        ("OmbroDir X",        f"{p_dir_x:.4f}",  COR_LABEL),
        ("OmbroDir Y",        f"{p_dir_y:.4f}",  COR_LABEL),
        ("-- Olhos --",       None,               COR_GRUPO),
        ("Eye Ratio Esq",     f"{eye_esq:.4f}",  COR_LABEL),
        ("Eye Ratio Dir",     f"{eye_dir:.4f}",  COR_LABEL),
        ("-- Sobrancelhas --", None,              COR_GRUPO),
        ("Brow Ratio Esq",    f"{brow_esq:.4f}", COR_LABEL),
        ("Brow Ratio Dir",    f"{brow_dir:.4f}", COR_LABEL),
        ("-- Boca --",        None,               COR_GRUPO),
        ("Mouth Ratio W",     f"{mouth_w:.4f}",  COR_LABEL),
        ("Mouth Ratio H",     f"{mouth_h:.4f}",  COR_LABEL),
        ("-- Pupilas --",     None,               COR_GRUPO),
        ("Pupil X Esq",       f"{pupil_ex:.4f}", COR_LABEL),
        ("Pupil Y Esq",       f"{pupil_ey:.4f}", COR_LABEL),
        ("-- Head Pose --",   None,               COR_GRUPO),
        ("Pitch",             f"{pitch:.2f}",    COR_LABEL),  # Inclinação frente/trás
        ("Yaw",               f"{yaw:.2f}",      COR_LABEL),  # Rotação esquerda/direita
        ("Roll",              f"{roll:.2f}",     COR_LABEL),  # Tombamento lateral
    ]

    espaco   = 16    # Espaçamento vertical em pixels entre cada linha
    mx       = 10    # Margem esquerda
    inicio_y = 60    # Posição Y inicial — alto o suficiente para não bater na janela
    largura  = 180   # Largura do painel para o fundo semi-transparente

    # Fundo semi-transparente cobrindo todas as linhas
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay,
                  (mx - 5, inicio_y - 15),
                  (mx + largura, inicio_y + len(linhas) * espaco + 5),
                  (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)

    for i, (label, valor, cor) in enumerate(linhas):
        y = inicio_y + i * espaco

        # Escreve o label (nome da métrica)
        cv2.putText(frame_bgr, label, (mx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, cor, 1)

        # Se tiver valor (não é linha de seção), escreve o número à direita
        if valor is not None:
            cv2.putText(frame_bgr, valor, (mx + 110, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COR_VALOR, 1)


# ═══════════════════════════════════════════════════════════════════
#  4. GRÁFICO DE HISTÓRICO (canto inferior esquerdo)
# ═══════════════════════════════════════════════════════════════════

def desenhar_historico(frame_bgr):
    """
    Desenha um gráfico de linhas mostrando a evolução das emoções
    nos últimos HISTORICO_MAX frames (~4 segundos a 30fps).
    Cada emoção tem sua linha na cor correspondente.
    """
    h, w = frame_bgr.shape[:2]
    gw, gh = 260, 100   # Largura e altura do gráfico em pixels
    gx, gy = 10, h - gh - 40   # Posição: canto inferior esquerdo com margem

    # Fundo semi-transparente do gráfico
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (gx, gy - 20), (gx + gw, gy + gh + 25), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.65, frame_bgr, 0.35, 0, frame_bgr)

    cv2.putText(frame_bgr, "Historico de Emocoes", (gx, gy - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    n = HISTORICO_MAX
    for emocao in ["tedio", "confusao", "sono", "surpresa"]:
        dados_plot = list(historico[emocao])  # Converte deque para lista
        cor = CORES[emocao]

        # Mapeia cada valor para coordenadas do gráfico:
        # X = posição no tempo (frame mais antigo à esquerda, mais novo à direita)
        # Y = altura proporcional à confiança (0.0 = base, 1.0 = topo)
        pts = [
            (gx + int(j * gw / n),        # X: distribui os N frames na largura gw
             gy + gh - int(v * gh))        # Y: inverte porque Y cresce para baixo na tela
            for j, v in enumerate(dados_plot)
        ]

        # Liga os pontos consecutivos com linhas formando o gráfico
        for j in range(1, len(pts)):
            cv2.line(frame_bgr, pts[j - 1], pts[j], cor, 1)

    # Linhas de base (inferior) e topo do gráfico
    cv2.line(frame_bgr, (gx, gy + gh), (gx + gw, gy + gh), (80, 80, 80), 1)
    cv2.line(frame_bgr, (gx, gy),      (gx + gw, gy),      (50, 50, 50), 1)

    # Legenda abaixo do gráfico — quadradinho colorido + nome abreviado
    for i, emocao in enumerate(["tedio", "confusao", "sono", "surpresa"]):
        lx = gx + i * 65   # Espaçamento horizontal entre as legendas
        ly = gy + gh + 18
        cv2.rectangle(frame_bgr, (lx, ly - 8), (lx + 10, ly), CORES[emocao], -1)
        # emocao[:4] pega as 4 primeiras letras para economizar espaço
        cv2.putText(frame_bgr, emocao[:4].capitalize(), (lx + 14, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, CORES[emocao], 1)


# ═══════════════════════════════════════════════════════════════════
#  5. ROSTO — GEOMETRIA ESCULPIDA COM DESTAQUE POR EMOÇÃO
# ═══════════════════════════════════════════════════════════════════

def desenhar_rosto_manual(frame_bgr, landmarks, width, height, emocao_ativa="neutro"):
    """
    Desenha o rosto usando os landmarks do MediaPipe com linhas personalizadas.
    A região de interesse muda de cor e espessura conforme a emoção detectada:
      - Sono/Surpresa → olhos destacados
      - Confusão/Surpresa → sobrancelhas destacadas
      - Tédio/Sono → boca destacada
    """

    def ligar_pontos(conexoes, cor, espessura=1):
        """Liga pares de landmarks com linhas — recebe lista de tuplas (idx1, idx2)."""
        for p1, p2 in conexoes:
            x1, y1 = int(landmarks[p1].x * width),  int(landmarks[p1].y * height)
            x2, y2 = int(landmarks[p2].x * width),  int(landmarks[p2].y * height)
            cv2.line(frame_bgr, (x1, y1), (x2, y2), cor, espessura)

    COR_BASE     = (160, 160, 160)              # Cinza — regiões não destacadas
    COR_DESTAQUE = CORES.get(emocao_ativa, COR_BASE)  # Cor da emoção ativa

    # ── Contorno oval do rosto ───────────────────────────────────────
    # Lista de índices de landmarks que formam o contorno externo do rosto.
    # O índice 10 aparece no início e no final para fechar o ciclo.
    contorno = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]
    for i in range(len(contorno) - 1):
        p1, p2 = contorno[i], contorno[i + 1]
        x1, y1 = int(landmarks[p1].x * width),  int(landmarks[p1].y * height)
        x2, y2 = int(landmarks[p2].x * width),  int(landmarks[p2].y * height)
        cv2.line(frame_bgr, (x1, y1), (x2, y2), COR_BASE, 1)

    # ── Olhos — destacados em sono e surpresa ────────────────────────
    # Sono: olhos fechando | Surpresa: olhos abrindo
    cor_olho = COR_DESTAQUE if emocao_ativa in ["sono", "surpresa"] else COR_BASE
    esp_olho = 2            if emocao_ativa in ["sono", "surpresa"] else 1
    ligar_pontos(mp_face_mesh.FACEMESH_LEFT_EYE,  cor_olho, esp_olho)
    ligar_pontos(mp_face_mesh.FACEMESH_RIGHT_EYE, cor_olho, esp_olho)

    def desenhar_iris(indices, cor):
        """Calcula o centro dos landmarks da íris e desenha um círculo."""
        xs = [landmarks[i].x * width  for i in indices]
        ys = [landmarks[i].y * height for i in indices]
        cx, cy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))
        # Íris maior quando sono/surpresa para chamar atenção visual
        raio = 4 if emocao_ativa in ["sono", "surpresa"] else 2
        cv2.circle(frame_bgr, (cx, cy), raio, cor, -1)

    desenhar_iris([468, 469, 470, 471], cor_olho)  # Íris esquerda (landmarks 468-471)
    desenhar_iris([473, 474, 475, 476], cor_olho)  # Íris direita  (landmarks 473-476)

    # ── Sobrancelhas — destacadas em confusão e surpresa ────────────
    # Confusão: sobrancelha desce (franze) | Surpresa: sobrancelha sobe
    cor_sob = COR_DESTAQUE if emocao_ativa in ["confusao", "surpresa"] else COR_BASE
    esp_sob = 2            if emocao_ativa in ["confusao", "surpresa"] else 1
    ligar_pontos(mp_face_mesh.FACEMESH_LEFT_EYEBROW,  cor_sob, esp_sob)
    ligar_pontos(mp_face_mesh.FACEMESH_RIGHT_EYEBROW, cor_sob, esp_sob)

    # ── Boca — destacada em tédio e sono ────────────────────────────
    # Tédio: boca levemente aberta | Sono: boca aberta no bocejo
    cor_boca = COR_DESTAQUE if emocao_ativa in ["tedio", "sono"] else COR_BASE
    esp_boca = 3            if emocao_ativa in ["tedio", "sono"] else 1
    ligar_pontos(mp_face_mesh.FACEMESH_LIPS, cor_boca, esp_boca)

    # ── Geometria do nariz e queixo (sempre no tom base) ────────────
    triangulos = [
        (1, 4), (1, 19), (1, 275), (4, 19), (4, 275),   # Triângulos da ponta do nariz
        (152, 148), (152, 377), (148, 176), (377, 400)   # Região do queixo
    ]
    ligar_pontos(triangulos, COR_BASE, 1)


# ═══════════════════════════════════════════════════════════════════
#  6. CORPO
# ═══════════════════════════════════════════════════════════════════

def desenhar_corpo_limpo(frame_bgr, pose_landmarks, width, height):
    """
    Desenha o esqueleto do corpo usando landmarks de pose do MediaPipe.
    Processa apenas os landmarks de índice 11 em diante (ombros, braços,
    quadril, pernas) — os índices 0-10 são do rosto e já são tratados
    separadamente pela função de rosto.
    Só desenha pontos/conexões com visibilidade acima de 50% para evitar
    artefatos quando partes do corpo estão fora do frame.
    """
    p = pose_landmarks.landmark

    # Desenha os pontos (círculos vermelhos escuros) em cada landmark visível
    for i in range(11, 33):
        lm = p[i]
        if lm.visibility > 0.5:   # Ignora landmarks com baixa confiança
            cx, cy = int(lm.x * width), int(lm.y * height)
            cv2.circle(frame_bgr, (cx, cy), 3, (0, 0, 200), -1)

    # Desenha as conexões (linhas brancas) entre landmarks do corpo
    for conexao in mp_holistic.POSE_CONNECTIONS:
        pt1, pt2 = conexao
        if pt1 > 10 and pt2 > 10:   # Ignora conexões que envolvem landmarks do rosto
            lm1, lm2 = p[pt1], p[pt2]
            if lm1.visibility > 0.5 and lm2.visibility > 0.5:
                cx1, cy1 = int(lm1.x * width),  int(lm1.y * height)
                cx2, cy2 = int(lm2.x * width),  int(lm2.y * height)
                cv2.line(frame_bgr, (cx1, cy1), (cx2, cy2), (200, 200, 200), 1)


# ═══════════════════════════════════════════════════════════════════
#  7. MÃOS
# ═══════════════════════════════════════════════════════════════════

def desenhar_maos(frame_bgr, left_hand_landmarks, right_hand_landmarks):
    """
    Desenha os landmarks das mãos usando a função padrão do MediaPipe,
    com estilos customizados para manter consistência visual com o resto
    do projeto (espessura 1, mesmas cores do corpo).
    DrawingSpec define: cor, espessura das linhas e raio dos círculos.
    """
    estilo_conexao = mp_drawing.DrawingSpec(color=(200, 200, 200), thickness=1, circle_radius=2)  # Linhas cinzas
    estilo_ponto   = mp_drawing.DrawingSpec(color=(0, 0, 200),     thickness=1, circle_radius=2)  # Pontos azul escuro

    if left_hand_landmarks:
        mp_drawing.draw_landmarks(frame_bgr, left_hand_landmarks,
                                  mp_holistic.HAND_CONNECTIONS,
                                  estilo_ponto, estilo_conexao)
    if right_hand_landmarks:
        mp_drawing.draw_landmarks(frame_bgr, right_hand_landmarks,
                                  mp_holistic.HAND_CONNECTIONS,
                                  estilo_ponto, estilo_conexao)