import cv2
import mediapipe as mp
import numpy as np
import time
import os

import calculos
import dados
import visual
import extrator


# ═══════════════════════════════════════════════════════════════════
#  ESTRUTURA DE PASTAS
# ═══════════════════════════════════════════════════════════════════
#  projeto/
#  ├── codigo/
#  └── dados/
#      ├── csv/aluno_xx/
#      ├── json/
#      ├── videos/aluno_xx/
#      └── frames/aluno_xx/sessao_YYYYMMDD_HHMMSS/

BASE_DADOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dados')

def montar_pastas(nome_aluno):
    pastas = {
        "csv":    os.path.join(BASE_DADOS, "csv",    nome_aluno),
        "json":   os.path.join(BASE_DADOS, "json"),
        "videos": os.path.join(BASE_DADOS, "videos", nome_aluno),
        "frames": os.path.join(BASE_DADOS, "frames", nome_aluno),
    }
    for pasta in pastas.values():
        os.makedirs(pasta, exist_ok=True)
    return pastas


# ═══════════════════════════════════════════════════════════════════
#  IDENTIFICAÇÃO DO ALUNO
# ═══════════════════════════════════════════════════════════════════
print("=== SISTEMA DE COLETA MULTIMODAL ===")
nome_aluno     = input("Digite o nome ou ID do aluno (ex: aluno_01): ").strip()
carimbo_tempo  = time.strftime('%Y%m%d_%H%M%S')
pastas         = montar_pastas(nome_aluno)

arquivo_perfil = os.path.join(pastas["json"],   f"perfil_{nome_aluno}.json")
arquivo_csv    = os.path.join(pastas["csv"],    f"dados_{nome_aluno}_{carimbo_tempo}.csv")
arquivo_video  = os.path.join(pastas["videos"], f"sessao_{nome_aluno}_{carimbo_tempo}.mp4")

pasta_frames_sessao = os.path.join(pastas["frames"], f"sessao_{carimbo_tempo}")
os.makedirs(pasta_frames_sessao, exist_ok=True)

TEMPO_CALIBRACAO  = 10
coleta_temporaria = []
calibrado         = False

dados.criar_planilha(arquivo_csv)
ponto_zero = dados.carregar_perfil(arquivo_perfil)

if ponto_zero:
    print(f"\n✅ Perfil de '{nome_aluno}' encontrado!")
    escolha = input("👉 Usar calibração antiga (S) ou recalibrar (N)? [S/N]: ").strip().upper()
    if escolha == 'S':
        calibrado = True
        print("✅ Carregando estado neutro antigo...")
    else:
        calibrado  = False
        ponto_zero = None
        print("⚠️ Iniciando nova calibração (10s)...")
else:
    print(f"⚠️ Perfil novo. Prepare '{nome_aluno}' para calibração (10s).")


# ═══════════════════════════════════════════════════════════════════
#  CÂMERA E GRAVADOR
# ═══════════════════════════════════════════════════════════════════
mp_holistic = mp.solutions.holistic

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 1280)
cap.set(4, 720)

print("📷 Medindo FPS real da câmera...")
t0 = time.time()
for _ in range(30):
    cap.read()
fps_real = 30 / (time.time() - t0)
print(f"   FPS real: {fps_real:.1f}")

fps_gravacao       = max(fps_real / 2, 10)
intervalo_gravacao = 2

fourcc       = cv2.VideoWriter_fourcc(*'mp4v')
video_writer = cv2.VideoWriter(arquivo_video, fourcc, fps_gravacao, (1280, 720))

frame_count   = 0
tempo_inicial = time.time()
print(f"🎬 Gravando em: {arquivo_video} ({fps_gravacao:.0f}fps)")


# ═══════════════════════════════════════════════════════════════════
#  LOOP PRINCIPAL
# ═══════════════════════════════════════════════════════════════════
with mp_holistic.Holistic(
    refine_face_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while cap.isOpened():
        sucesso, frame = cap.read()
        if not sucesso:
            continue

        frame_count += 1
        tempo_atual  = round(time.time() - tempo_inicial, 2)
        height, width, _ = frame.shape

        frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultados = holistic.process(frame_rgb)
        frame_bgr  = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        cam_matrix = np.array([
            [width, 0,     width  / 2],
            [0,     width, height / 2],
            [0,     0,     1         ]
        ], dtype="double")

        p_esq_x, p_esq_y, p_dir_x, p_dir_y   = 0.0, 0.0, 0.0, 0.0
        eye_esq,  eye_dir                       = 0.0, 0.0
        brow_esq, brow_dir                      = 0.0, 0.0
        mouth_w,  mouth_h                       = 0.0, 0.0
        pupil_ex, pupil_ey, pupil_dx, pupil_dy = 0.0, 0.0, 0.0, 0.0
        pitch, yaw, roll                        = 0.0, 0.0, 0.0
        emocao_ativa                            = "neutro"

        # ── Corpo ────────────────────────────────────────────────
        if resultados.pose_landmarks:
            p = resultados.pose_landmarks.landmark
            p_esq_x, p_esq_y = p[11].x, p[11].y
            p_dir_x, p_dir_y = p[12].x, p[12].y
            visual.desenhar_corpo_limpo(frame_bgr, resultados.pose_landmarks, width, height)

        # ── Mãos ─────────────────────────────────────────────────
        visual.desenhar_maos(frame_bgr,
                             resultados.left_hand_landmarks,
                             resultados.right_hand_landmarks)

        # ── Rosto ────────────────────────────────────────────────
        if resultados.face_landmarks:
            landmarks = resultados.face_landmarks.landmark
            marcos    = calculos.MARCOS

            ref_esq = landmarks[marcos['LADO_ROSTO_ESQ']]
            ref_dir = landmarks[marcos['LADO_ROSTO_DIR']]

            eye_esq  = calculos.calcular_distancia_normalizada(landmarks[marcos['OLHO_ESQ_CIMA']],   landmarks[marcos['OLHO_ESQ_BAIXO']],  ref_esq, ref_dir)
            eye_dir  = calculos.calcular_distancia_normalizada(landmarks[marcos['OLHO_DIR_CIMA']],   landmarks[marcos['OLHO_DIR_BAIXO']],  ref_esq, ref_dir)
            brow_esq = calculos.calcular_distancia_normalizada(landmarks[marcos['SOBRANCELHA_ESQ']], landmarks[marcos['OLHO_ESQ_CIMA']],   ref_esq, ref_dir)
            brow_dir = calculos.calcular_distancia_normalizada(landmarks[marcos['SOBRANCELHA_DIR']], landmarks[marcos['OLHO_DIR_CIMA']],   ref_esq, ref_dir)
            mouth_w  = calculos.calcular_distancia_normalizada(landmarks[marcos['BOCA_DIR']],        landmarks[marcos['BOCA_ESQ']],        ref_esq, ref_dir)
            mouth_h  = calculos.calcular_distancia_normalizada(landmarks[marcos['BOCA_BAIXO']],      landmarks[marcos['BOCA_CIMA']],       ref_esq, ref_dir)

            pupil_ex, pupil_ey = landmarks[marcos['PUPILA_ESQ']].x, landmarks[marcos['PUPILA_ESQ']].y
            pupil_dx, pupil_dy = landmarks[marcos['PUPILA_DIR']].x, landmarks[marcos['PUPILA_DIR']].y

            # ── Head Pose ────────────────────────────────────────
            image_points = np.array([
                [landmarks[marcos['NARIZ']].x          * width,  landmarks[marcos['NARIZ']].y          * height],
                [landmarks[marcos['QUEIXO']].x         * width,  landmarks[marcos['QUEIXO']].y         * height],
                [landmarks[marcos['CANTO_OLHO_ESQ']].x * width,  landmarks[marcos['CANTO_OLHO_ESQ']].y * height],
                [landmarks[marcos['CANTO_OLHO_DIR']].x * width,  landmarks[marcos['CANTO_OLHO_DIR']].y * height],
                [landmarks[marcos['BOCA_ESQ']].x       * width,  landmarks[marcos['BOCA_ESQ']].y       * height],
                [landmarks[marcos['BOCA_DIR']].x       * width,  landmarks[marcos['BOCA_DIR']].y       * height],
            ], dtype="double")

            model_points = np.array([
                (0.0,    0.0,    0.0  ),
                (0.0,   -330.0, -65.0 ),
                (-225.0, 170.0, -135.0),
                ( 225.0, 170.0, -135.0),
                (-150.0,-150.0, -125.0),
                ( 150.0,-150.0, -125.0),
            ])

            _, rvec, tvec = cv2.solvePnP(model_points, image_points, cam_matrix,
                                         np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
            rmat, _ = cv2.Rodrigues(rvec)
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(
                cv2.hconcat((rmat, tvec))
            )
            pitch, yaw, roll = euler_angles[0, 0], euler_angles[1, 0], euler_angles[2, 0]

            # Seta de direção da cabeça (verde dentro do limite, laranja além)
            # CORREÇÃO: usando visual.desenhar_direcao_cabeca em vez do cv2.line inline
            visual.desenhar_direcao_cabeca(frame_bgr, landmarks, width, height, yaw, pitch)

            # ── Calibração ───────────────────────────────────────
            if not calibrado:
                if tempo_atual <= TEMPO_CALIBRACAO:
                    coleta_temporaria.append([eye_esq, eye_dir, brow_esq, brow_dir, mouth_w, mouth_h])
                    visual.desenhar_barra_calibracao(frame_bgr, tempo_atual, TEMPO_CALIBRACAO)
                else:
                    if coleta_temporaria:
                        matriz   = np.array(coleta_temporaria)
                        mediana  = np.median(matriz, axis=0)
                        ponto_zero = {
                            "eye_esq":  mediana[0], "eye_dir":  mediana[1],
                            "brow_esq": mediana[2], "brow_dir": mediana[3],
                            "mouth_w":  mediana[4], "mouth_h":  mediana[5]
                        }
                        dados.salvar_perfil(arquivo_perfil, ponto_zero)
                        calibrado = True
                        print(f"✅ Calibração concluída! ({len(coleta_temporaria)} frames)")

            elif ponto_zero is not None:
                # CORREÇÃO: yaw agora é passado para exibir_desvios
                # Antes ficava no valor padrão 0.0 e o filtro nunca era ativado
                emocao_ativa = visual.exibir_desvios(
                    frame_bgr,
                    mouth_h,  ponto_zero["mouth_h"],
                    mouth_w,  ponto_zero["mouth_w"],
                    brow_esq, ponto_zero["brow_esq"],
                    eye_esq,  ponto_zero["eye_esq"],
                    yaw=yaw   # <── era o parâmetro que faltava
                )

            visual.desenhar_rosto_manual(frame_bgr, landmarks, width, height,
                                         emocao_ativa=emocao_ativa)

        # ── Painéis ──────────────────────────────────────────────
        visual.desenhar_painel_dados(frame_bgr,
                                     p_esq_x, p_esq_y, p_dir_x, p_dir_y,
                                     eye_esq, eye_dir,
                                     brow_esq, brow_dir,
                                     mouth_w, mouth_h,
                                     pupil_ex, pupil_ey, pupil_dx, pupil_dy,
                                     pitch, yaw, roll)
        visual.desenhar_historico(frame_bgr)

        # ── Gravação ─────────────────────────────────────────────
        if frame_count % intervalo_gravacao == 0:
            video_writer.write(frame_bgr)

        # ── CSV ──────────────────────────────────────────────────
        fmt = calculos.fmt
        dados_linha = [
            frame_count, fmt(tempo_atual),
            fmt(p_esq_x), fmt(p_esq_y), fmt(p_dir_x), fmt(p_dir_y),
            fmt(eye_esq), fmt(eye_dir),
            fmt(brow_esq), fmt(brow_dir),
            fmt(mouth_w), fmt(mouth_h),
            fmt(pupil_ex), fmt(pupil_ey), fmt(pupil_dx), fmt(pupil_dy),
            fmt(pitch), fmt(yaw), fmt(roll)
        ]
        dados.salvar_linha(arquivo_csv, dados_linha)

        cv2.imshow(f'Coletor IC - {nome_aluno}', frame_bgr)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
video_writer.release()
cv2.destroyAllWindows()
print(f"\nExperimento finalizado! Dados de {nome_aluno} salvos.")


# ═══════════════════════════════════════════════════════════════════
#  EXTRAÇÃO DE FRAMES AO FINAL
# ═══════════════════════════════════════════════════════════════════
print("\n⏳ Extraindo frames do vídeo gravado...")
extrator.extrair_frames(
    caminho_video=arquivo_video,
    pasta_frames=pasta_frames_sessao,
    intervalo=10
)

print("\n✅ Concluído!")
print(f"   CSV    → {arquivo_csv}")
print(f"   JSON   → {arquivo_perfil}")
print(f"   Vídeo  → {arquivo_video}")
print(f"   Frames → {pasta_frames_sessao}")