import cv2          # Biblioteca de visão computacional — captura câmera, desenha na tela, salva vídeo
import mediapipe as mp  # Framework do Google para detecção de corpo, rosto e mãos em tempo real
import numpy as np  # Biblioteca de cálculo matemático — usada para matrizes, medianas e álgebra linear
import time         # Controle de tempo — mede duração da sessão e gera carimbos de data/hora
import os           # Manipulação de arquivos e pastas do sistema operacional

# Módulos próprios do projeto
import calculos  # Funções matemáticas: distâncias normalizadas, head pose, landmarks do rosto
import dados     # Funções de persistência: criar/salvar planilha CSV e perfil JSON do aluno
import visual    # Funções de desenho: rosto, corpo, mãos, painéis de emoções e gráfico histórico
import extrator  # Função de extração de frames do vídeo gravado


# ═══════════════════════════════════════════════════════════════════
#  ESTRUTURA DE PASTAS DO PROJETO
# ═══════════════════════════════════════════════════════════════════
#
#  projeto/
#  ├── codigo/             ← todos os arquivos .py ficam aqui
#  └── dados/
#      ├── csv/            ← uma planilha por sessão de cada aluno
#      ├── json/           ← um perfil por aluno (calibração salva permanentemente)
#      ├── videos/
#      │   └── aluno_xx/   ← vídeos gravados separados por aluno
#      └── frames/
#          └── aluno_xx/   ← frames extraídos automaticamente ao final de cada sessão
#
# ═══════════════════════════════════════════════════════════════════

BASE_DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dados')

def montar_pastas(nome_aluno):
    """
    Cria toda a estrutura de pastas necessária para o aluno (se ainda não existir)
    e retorna um dicionário com os caminhos prontos para uso.
    exist_ok=True evita erro caso a pasta já exista.
    """
    pastas = {
        "csv":    os.path.join(BASE_DADOS, "csv"),
        "json":   os.path.join(BASE_DADOS, "json"),
        "videos": os.path.join(BASE_DADOS, "videos", nome_aluno),
        "frames": os.path.join(BASE_DADOS, "frames", nome_aluno),
    }
    for pasta in pastas.values():
        os.makedirs(pasta, exist_ok=True)
    return pastas


# ═══════════════════════════════════════════════════════════════════
#  IDENTIFICAÇÃO DO ALUNO E ORGANIZAÇÃO DOS ARQUIVOS
# ═══════════════════════════════════════════════════════════════════

print("=== SISTEMA DE COLETA MULTIMODAL ===")
nome_aluno = input("Digite o nome ou ID do aluno (ex: aluno_01): ").strip()

# Carimbo de tempo no formato AAAAMMDD_HHMMSS — garante que cada sessão
# gere arquivos únicos sem sobrescrever sessões anteriores do mesmo aluno
carimbo_tempo = time.strftime('%Y%m%d_%H%M%S')
pastas = montar_pastas(nome_aluno)

# O JSON NÃO leva data/hora — é o perfil permanente do aluno,
# reutilizado em todas as sessões para não precisar recalibrar sempre
arquivo_perfil = os.path.join(pastas["json"], f"perfil_{nome_aluno}.json")

# CSV e Vídeo levam data/hora — cada sessão gera seus próprios arquivos,
# permitindo comparar sessões diferentes do mesmo aluno ao longo do tempo
arquivo_csv   = os.path.join(pastas["csv"],    f"dados_{nome_aluno}_{carimbo_tempo}.csv")
arquivo_video = os.path.join(pastas["videos"], f"sessao_{nome_aluno}_{carimbo_tempo}.mp4")

# Subpasta de frames também recebe carimbo de tempo para separar sessões
pasta_frames_sessao = os.path.join(pastas["frames"], f"sessao_{carimbo_tempo}")
os.makedirs(pasta_frames_sessao, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# Variáveis de controle da calibração
TEMPO_CALIBRACAO  = 10   # duração em segundos da fase de calibração
coleta_temporaria = []   # lista que acumula os valores do rosto durante a calibração
calibrado         = False

# Cria a planilha CSV já com o cabeçalho das colunas
dados.criar_planilha(arquivo_csv)

# Tenta carregar o perfil salvo do aluno (retorna None se não existir)
ponto_zero = dados.carregar_perfil(arquivo_perfil)

# ─────────────────────────────────────────────────────────────────
# LÓGICA DE CALIBRAÇÃO: verifica se o aluno já tem perfil salvo
if ponto_zero:
    print(f"\n✅ Perfil de '{nome_aluno}' encontrado no sistema!")
    escolha = input("👉 Deseja usar a calibração antiga (S) ou recalibrar o aluno (N)? [S/N]: ").strip().upper()

    if escolha == 'S':
        # Reutiliza o ponto zero já salvo — pula os 10 segundos de calibração
        calibrado = True
        print("✅ Carregando estado neutro antigo. Pulando calibração...")
    else:
        # Força nova calibração — apaga o ponto zero da memória
        # (o arquivo JSON só será sobrescrito ao final da nova calibração)
        calibrado  = False
        ponto_zero = None
        print("⚠️ Iniciando nova calibração. Prepare o aluno (10s)...")
else:
    # Primeiro uso deste aluno — calibração obrigatória
    print(f"⚠️ Perfil novo. Prepare o aluno '{nome_aluno}' para calibração (10s).")


# ═══════════════════════════════════════════════════════════════════
#  CONFIGURAÇÃO DA CÂMERA E DO GRAVADOR DE VÍDEO
# ═══════════════════════════════════════════════════════════════════

mp_holistic = mp.solutions.holistic  # Modelo holístico do MediaPipe (corpo + rosto + mãos)

# Abre a câmera padrão (índice 0) usando o backend DirectShow do Windows (CAP_DSHOW)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 1280)  # Define largura do frame em pixels
cap.set(4, 720)   # Define altura do frame em pixels

# ─────────────────────────────────────────────────────────────────
# MEDIÇÃO DO FPS REAL DA CÂMERA
# A câmera pode reportar um FPS incorreto via CAP_PROP_FPS,
# então medimos na prática lendo 30 frames e cronometrando o tempo.
# Isso evita que o vídeo gravado fique acelerado ou em câmera lenta.
print("📷 Medindo FPS real da câmera...")
frames_teste = 30
t0 = time.time()
for _ in range(frames_teste):
    cap.read()
fps_real = frames_teste / (time.time() - t0)
print(f"   FPS real detectado: {fps_real:.1f}")

# Grava a metade do FPS real para reduzir o tamanho do arquivo de vídeo.
# Mínimo de 10fps para manter fluidez mínima na reprodução.
fps_gravacao       = max(fps_real / 2, 10)
intervalo_gravacao = 2  # Salva 1 frame a cada 2 capturados (equivalente ao fps/2 acima)

# Codec MP4V — boa compressão, compatível com a maioria dos players
fourcc       = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(arquivo_video, fourcc, fps_gravacao, (1280, 720))

frame_count   = 0
tempo_inicial = time.time()

print(f"🎬 Gravando sessão em: {arquivo_video} ({fps_gravacao:.0f}fps)")


# ═══════════════════════════════════════════════════════════════════
#  LOOP PRINCIPAL — processa cada frame da câmera
# ═══════════════════════════════════════════════════════════════════

# O bloco 'with' garante que o modelo MediaPipe seja liberado corretamente ao sair
with mp_holistic.Holistic(
    refine_face_landmarks=True,      # Ativa landmarks de íris (468–477) — necessário para pupila
    min_detection_confidence=0.5,    # Confiança mínima para detectar um novo rosto/corpo
    min_tracking_confidence=0.5      # Confiança mínima para continuar rastreando entre frames
) as holistic:

    while cap.isOpened():
        sucesso, frame = cap.read()  # Lê o próximo frame da câmera
        if not sucesso:
            continue  # Ignora frames corrompidos ou perdidos

        frame_count += 1
        tempo_atual  = round(time.time() - tempo_inicial, 2)  # Tempo em segundos desde o início
        height, width, _ = frame.shape  # Dimensões do frame (altura, largura, canais de cor)

        # MediaPipe espera imagem em RGB, mas OpenCV captura em BGR — converte antes de processar
        frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultados = holistic.process(frame_rgb)  # Roda a detecção completa no frame
        # Converte de volta para BGR para desenhar com OpenCV
        frame_bgr  = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # Matriz intrínseca da câmera — usada para estimar a pose da cabeça (Head Pose)
        # Assume distância focal = largura da imagem e centro óptico = centro do frame
        cam_matrix = np.array([
            [width, 0,     width  / 2],
            [0,     width, height / 2],
            [0,     0,     1         ]
        ], dtype="double")

        # Inicializa todas as métricas com zero — serão preenchidas se os landmarks forem detectados
        p_esq_x, p_esq_y, p_dir_x, p_dir_y   = 0.0, 0.0, 0.0, 0.0
        eye_esq, eye_dir                        = 0.0, 0.0
        brow_esq, brow_dir                      = 0.0, 0.0
        mouth_w, mouth_h                        = 0.0, 0.0
        pupil_ex, pupil_ey, pupil_dx, pupil_dy = 0.0, 0.0, 0.0, 0.0
        pitch, yaw, roll                        = 0.0, 0.0, 0.0
        emocao_ativa                            = "neutro"

        # ── 1. CORPO ────────────────────────────────────────────────
        # Extrai coordenadas dos ombros (landmarks 11 e 12 do modelo de pose)
        # e desenha o esqueleto do corpo na tela
        if resultados.pose_landmarks:
            p = resultados.pose_landmarks.landmark
            p_esq_x, p_esq_y = p[11].x, p[11].y  # Ombro esquerdo (normalizado 0-1)
            p_dir_x, p_dir_y = p[12].x, p[12].y  # Ombro direito  (normalizado 0-1)
            visual.desenhar_corpo_limpo(frame_bgr, resultados.pose_landmarks, width, height)

        # ── 2. MÃOS ─────────────────────────────────────────────────
        # Desenha os landmarks das mãos esquerda e direita, se detectadas
        visual.desenhar_maos(frame_bgr,
                             resultados.left_hand_landmarks,
                             resultados.right_hand_landmarks)

        # ── 3. ROSTO ────────────────────────────────────────────────
        if resultados.face_landmarks:
            landmarks = resultados.face_landmarks.landmark  # Lista com 478 pontos do rosto
            marcos    = calculos.MARCOS  # Dicionário com os índices dos landmarks relevantes

            # Pontos de referência nas laterais do rosto — usados para normalizar as distâncias,
            # compensando variações de distância entre o aluno e a câmera
            ref_esq = landmarks[marcos['LADO_ROSTO_ESQ']]
            ref_dir = landmarks[marcos['LADO_ROSTO_DIR']]

            # Calcula razões normalizadas: distância entre dois pontos dividida pela largura do rosto
            # Isso torna as medidas independentes de quão perto ou longe o aluno está da câmera
            eye_esq  = calculos.calcular_distancia_normalizada(landmarks[marcos['OLHO_ESQ_CIMA']],   landmarks[marcos['OLHO_ESQ_BAIXO']],  ref_esq, ref_dir)  # Abertura olho esq
            eye_dir  = calculos.calcular_distancia_normalizada(landmarks[marcos['OLHO_DIR_CIMA']],   landmarks[marcos['OLHO_DIR_BAIXO']],  ref_esq, ref_dir)  # Abertura olho dir
            brow_esq = calculos.calcular_distancia_normalizada(landmarks[marcos['SOBRANCELHA_ESQ']], landmarks[marcos['OLHO_ESQ_CIMA']],   ref_esq, ref_dir)  # Altura sobrancelha esq
            brow_dir = calculos.calcular_distancia_normalizada(landmarks[marcos['SOBRANCELHA_DIR']], landmarks[marcos['OLHO_DIR_CIMA']],   ref_esq, ref_dir)  # Altura sobrancelha dir
            mouth_w  = calculos.calcular_distancia_normalizada(landmarks[marcos['BOCA_DIR']],        landmarks[marcos['BOCA_ESQ']],        ref_esq, ref_dir)  # Largura da boca
            mouth_h  = calculos.calcular_distancia_normalizada(landmarks[marcos['BOCA_BAIXO']],      landmarks[marcos['BOCA_CIMA']],       ref_esq, ref_dir)  # Altura da boca

            # Coordenadas absolutas das pupilas (0-1, normalizadas pelo tamanho do frame)
            pupil_ex, pupil_ey = landmarks[marcos['PUPILA_ESQ']].x, landmarks[marcos['PUPILA_ESQ']].y
            pupil_dx, pupil_dy = landmarks[marcos['PUPILA_DIR']].x, landmarks[marcos['PUPILA_DIR']].y

            # ── CALIBRAÇÃO ──────────────────────────────────────────
            if not calibrado:
                if tempo_atual <= TEMPO_CALIBRACAO:
                    # Fase de coleta: acumula os valores do rosto neutro do aluno
                    coleta_temporaria.append([eye_esq, eye_dir, brow_esq, brow_dir, mouth_w, mouth_h])
                    visual.desenhar_barra_calibracao(frame_bgr, tempo_atual, TEMPO_CALIBRACAO)
                else:
                    # Fase de cálculo: usa a mediana dos frames coletados como ponto zero
                    # A mediana é mais robusta que a média — ignora frames ruins ou piscadas
                    if coleta_temporaria:
                        matriz  = np.array(coleta_temporaria)
                        mediana = np.median(matriz, axis=0)
                        ponto_zero = {
                            "eye_esq":  mediana[0], "eye_dir":  mediana[1],
                            "brow_esq": mediana[2], "brow_dir": mediana[3],
                            "mouth_w":  mediana[4], "mouth_h":  mediana[5]
                        }
                        dados.salvar_perfil(arquivo_perfil, ponto_zero)  # Salva o JSON permanente
                        calibrado = True
                        print(f"✅ Calibração concluída! ({len(coleta_temporaria)} frames salvos).")

            elif ponto_zero is not None:
                # Fase de análise: calcula o desvio em relação ao neutro e detecta emoções.
                # A função retorna a emoção dominante para destacar a região correta no rosto.
                emocao_ativa = visual.exibir_desvios(
                    frame_bgr,
                    mouth_h,  ponto_zero["mouth_h"],   # Altura atual vs neutro
                    mouth_w,  ponto_zero["mouth_w"],   # Largura atual vs neutro
                    brow_esq, ponto_zero["brow_esq"],  # Sobrancelha atual vs neutro
                    eye_esq,  ponto_zero["eye_esq"]    # Olho atual vs neutro
                )

            # ── HEAD POSE (estimativa de orientação da cabeça) ───────
            # Usa solvePnP para estimar os ângulos 3D da cabeça a partir de 6 pontos 2D do rosto
            # e seus equivalentes em um modelo 3D genérico do crânio humano
            image_points = np.array([
                [landmarks[marcos['NARIZ']].x          * width,  landmarks[marcos['NARIZ']].y          * height],  # Ponta do nariz
                [landmarks[marcos['QUEIXO']].x         * width,  landmarks[marcos['QUEIXO']].y         * height],  # Queixo
                [landmarks[marcos['CANTO_OLHO_ESQ']].x * width,  landmarks[marcos['CANTO_OLHO_ESQ']].y * height],  # Canto olho esq
                [landmarks[marcos['CANTO_OLHO_DIR']].x * width,  landmarks[marcos['CANTO_OLHO_DIR']].y * height],  # Canto olho dir
                [landmarks[marcos['BOCA_ESQ']].x       * width,  landmarks[marcos['BOCA_ESQ']].y       * height],  # Canto boca esq
                [landmarks[marcos['BOCA_DIR']].x       * width,  landmarks[marcos['BOCA_DIR']].y       * height],  # Canto boca dir
            ], dtype="double")

            # Coordenadas 3D dos mesmos pontos em um modelo genérico do crânio (em mm)
            model_points = np.array([
                (0.0,    0.0,    0.0  ),  # Nariz (origem)
                (0.0,   -330.0, -65.0 ),  # Queixo
                (-225.0, 170.0, -135.0),  # Canto olho esquerdo
                ( 225.0, 170.0, -135.0),  # Canto olho direito
                (-150.0,-150.0, -125.0),  # Canto boca esquerdo
                ( 150.0,-150.0, -125.0),  # Canto boca direito
            ])

            # solvePnP resolve o problema Perspectiva-n-Pontos:
            # dado pontos 3D conhecidos e suas projeções 2D na imagem,
            # encontra a rotação (rvec) e translação (tvec) da câmera em relação ao objeto
            _, rvec, tvec = cv2.solvePnP(model_points, image_points, cam_matrix,
                                         np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)

            # Converte vetor de rotação (rvec) para matriz de rotação 3x3
            rmat, _ = cv2.Rodrigues(rvec)

            # Decompõe a matriz de projeção para obter os ângulos de Euler:
            # Pitch = inclinação frente/trás | Yaw = rotação esq/dir | Roll = tombamento lateral
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(cv2.hconcat((rmat, tvec)))
            pitch, yaw, roll = euler_angles[0, 0], euler_angles[1, 0], euler_angles[2, 0]

            # Projeta um eixo 3D na imagem e desenha a seta de direção do nariz
            imgpts  = calculos.draw_head_pose_vector(frame_bgr, rvec, tvec, cam_matrix)
            nose_2d = (int(landmarks[marcos['NARIZ']].x * width),
                       int(landmarks[marcos['NARIZ']].y * height))
            cv2.line(frame_bgr, nose_2d,
                     (int(imgpts[2].ravel()[0]), int(imgpts[2].ravel()[1])),
                     (255, 0, 0), 3)  # Seta azul indicando direção do olhar

            # Desenha o rosto com a região de interesse destacada pela emoção detectada
            visual.desenhar_rosto_manual(frame_bgr, landmarks, width, height,
                                         emocao_ativa=emocao_ativa)

        # ── 4. PAINÉIS DE INFORMAÇÃO (sempre desenhados por último) ─
        # O painel de dados exibe em tempo real os mesmos valores que vão para o CSV
        visual.desenhar_painel_dados(frame_bgr,
                                     p_esq_x, p_esq_y, p_dir_x, p_dir_y,
                                     eye_esq, eye_dir,
                                     brow_esq, brow_dir,
                                     mouth_w, mouth_h,
                                     pupil_ex, pupil_ey, pupil_dx, pupil_dy,
                                     pitch, yaw, roll)

        # O gráfico histórico mostra a evolução das emoções nos últimos ~4 segundos
        visual.desenhar_historico(frame_bgr)

        # ── 5. GRAVAÇÃO DO VÍDEO ─────────────────────────────────────
        # Salva 1 frame a cada 'intervalo_gravacao' para reduzir o tamanho do arquivo
        if frame_count % intervalo_gravacao == 0:
            video_writer.write(frame_bgr)  # frame_bgr = frame com todos os desenhos do HUD

        # ── 6. SALVAMENTO DOS DADOS NO CSV ───────────────────────────
        # Monta a linha de dados com todos os valores coletados neste frame
        # fmt() converte ponto decimal para vírgula (padrão brasileiro para Excel)
        fmt = calculos.fmt
        dados_linha = [
            frame_count, fmt(tempo_atual),                              # Identificação temporal
            fmt(p_esq_x), fmt(p_esq_y), fmt(p_dir_x), fmt(p_dir_y),   # Posição dos ombros
            fmt(eye_esq), fmt(eye_dir),                                 # Abertura dos olhos
            fmt(brow_esq), fmt(brow_dir),                               # Altura das sobrancelhas
            fmt(mouth_w), fmt(mouth_h),                                 # Dimensões da boca
            fmt(pupil_ex), fmt(pupil_ey), fmt(pupil_dx), fmt(pupil_dy), # Posição das pupilas
            fmt(pitch), fmt(yaw), fmt(roll)                             # Ângulos da cabeça
        ]
        dados.salvar_linha(arquivo_csv, dados_linha)

        # Exibe o frame processado na janela e aguarda 5ms pela tecla 'q' para encerrar
        cv2.imshow(f'Coletor IC - Analisando: {nome_aluno}', frame_bgr)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

# Libera a câmera, o gravador de vídeo e fecha todas as janelas do OpenCV
cap.release()
video_writer.release()
cv2.destroyAllWindows()
print(f"\nExperimento finalizado! Dados de {nome_aluno} salvos.")


# ═══════════════════════════════════════════════════════════════════
#  EXTRAÇÃO AUTOMÁTICA DE FRAMES AO FINAL DA SESSÃO
# ═══════════════════════════════════════════════════════════════════
# Após encerrar a sessão, abre o vídeo gravado e salva 1 frame a cada 10
# na pasta de frames do aluno, organizados por sessão
print("\n⏳ Iniciando extração de frames do vídeo gravado...")
extrator.extrair_frames(
    caminho_video=arquivo_video,
    pasta_frames=pasta_frames_sessao,
    intervalo=10  # Salva 1 frame a cada 10 — ajuste conforme necessidade
)

print("\n✅ Tudo pronto! Estrutura de saída:")
print(f"   CSV    → {arquivo_csv}")
print(f"   JSON   → {arquivo_perfil}")
print(f"   Vídeo  → {arquivo_video}")
print(f"   Frames → {pasta_frames_sessao}")