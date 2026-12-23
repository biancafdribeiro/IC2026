import cv2
import mediapipe as mp
import numpy as np
import time
import os
import sys
from collections import Counter

import calculos
import dados
import visual

# ═══════════════════════════════════════════════════════════════════
#  CONFIGURAÇÕES DO SANDBOX
# ═══════════════════════════════════════════════════════════════════
RODADA           = "regras_v3"  # nome desta rodada: entra no nome do CSV e do resumo
RODAR_RAPIDO     = True         # True = processa sem esperar o tempo real do vídeo
MOSTRAR_CADA     = 30           # no modo rápido, atualiza a janela a cada N frames
TEMPO_CALIBRACAO = 3            # segundos de calibração no início do vídeo

print("=== MODO DE TESTE DE ALGORITMO ===")
print(f"Rodada: {RODADA} | Modo rápido: {'sim' if RODAR_RAPIDO else 'não'}")

BASE_TESTE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pasta_teste')
os.makedirs(BASE_TESTE, exist_ok=True)

arquivo_video_teste  = os.path.join(BASE_TESTE, "video_teste.mp4")
arquivo_csv_teste    = os.path.join(BASE_TESTE, f"resultado_{RODADA}.csv")
arquivo_perfil_teste = os.path.join(BASE_TESTE, "perfil_teste.json")
arquivo_resumo       = os.path.join(BASE_TESTE, f"resumo_{RODADA}.txt")

if not os.path.exists(arquivo_video_teste):
    print("❌ Vídeo de teste não encontrado!")
    print(f"👉 Salve o vídeo em: {arquivo_video_teste}")
    sys.exit()

tamanho_video = os.path.getsize(arquivo_video_teste)


# ═══════════════════════════════════════════════════════════════════
#  PONTO ZERO: o perfil fica atrelado ao vídeo (pelo tamanho do arquivo).
#  Se o vídeo mudou, o perfil antigo é descartado automaticamente.
#  Se o vídeo é o mesmo, a pergunta S/N decide se reutiliza o perfil.
# ═══════════════════════════════════════════════════════════════════
coleta_temporaria = []
calibrado         = False
ponto_zero        = dados.carregar_perfil(arquivo_perfil_teste)

if ponto_zero and ponto_zero.get("video_tamanho") != tamanho_video:
    print("⚠️ O vídeo mudou desde a última calibração. Recalibrando automaticamente.")
    ponto_zero = None
elif ponto_zero:
    escolha = input("Usar a calibração salva deste vídeo (S) ou recalibrar (N)? [S/N]: ").strip().upper()
    if escolha == 'S':
        calibrado = True
        print("✅ Usando calibração salva.")
    else:
        ponto_zero = None

if not calibrado:
    print(f"⚠️ Calibrando nos primeiros {TEMPO_CALIBRACAO}s do vídeo...")

dados.criar_planilha(arquivo_csv_teste)


# ═══════════════════════════════════════════════════════════════════
#  LEITURA DO VÍDEO
# ═══════════════════════════════════════════════════════════════════
mp_holistic = mp.solutions.holistic
cap         = cv2.VideoCapture(arquivo_video_teste)

fps_video = cap.get(cv2.CAP_PROP_FPS)
if fps_video <= 0:
    fps_video = 30.0  # alguns vídeos não informam o fps; assume 30
atraso_frame = int(1000 / fps_video)

print(f"🎬 Lendo vídeo de teste ({fps_video:.1f} fps)...")

frame_count      = 0
sem_rosto        = 0
emocoes_contagem = Counter()   # emoção dominante por frame, após a calibração


# ═══════════════════════════════════════════════════════════════════
#  LOOP DE PROCESSAMENTO
# ═══════════════════════════════════════════════════════════════════
inicio = time.time()

with mp_holistic.Holistic(
    refine_face_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:

    while cap.isOpened():
        sucesso, frame = cap.read()
        if not sucesso:
            print("\n⏹️ Fim do vídeo de teste.")
            break

        frame_count += 1
        # Tempo pelo número do frame, não pelo relógio: o CSV é idêntico entre execuções
        tempo_atual = frame_count / fps_video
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

            visual.desenhar_direcao_cabeca(frame_bgr, landmarks, width, height, yaw, pitch)

            # ── Calibração (só roda enquanto não há ponto zero) ──
            if not calibrado:
                if tempo_atual <= TEMPO_CALIBRACAO:
                    coleta_temporaria.append([eye_esq, eye_dir, brow_esq, brow_dir, mouth_w, mouth_h])
                    visual.desenhar_barra_calibracao(frame_bgr, tempo_atual, TEMPO_CALIBRACAO)
                elif coleta_temporaria:
                    matriz  = np.array(coleta_temporaria)
                    mediana = np.median(matriz, axis=0)
                    ponto_zero = {
                        "eye_esq":  float(mediana[0]), "eye_dir":  float(mediana[1]),
                        "brow_esq": float(mediana[2]), "brow_dir": float(mediana[3]),
                        "mouth_w":  float(mediana[4]), "mouth_h":  float(mediana[5]),
                        "video":         os.path.basename(arquivo_video_teste),
                        "video_tamanho": tamanho_video,
                    }
                    dados.salvar_perfil(arquivo_perfil_teste, ponto_zero)
                    calibrado = True
                    print(f"✅ Calibração concluída! ({len(coleta_temporaria)} frames)")
                    coleta_temporaria = []

            # ── Inferência ───────────────────────────────────────
            if tempo_atual > TEMPO_CALIBRACAO and calibrado and ponto_zero is not None:
                emocao_ativa = visual.exibir_desvios(
                    frame_bgr,
                    mouth_h,  ponto_zero["mouth_h"],
                    mouth_w,  ponto_zero["mouth_w"],
                    brow_esq, ponto_zero["brow_esq"],
                    eye_esq,  ponto_zero["eye_esq"],
                    yaw=yaw
                )
                emocoes_contagem[emocao_ativa] += 1

            visual.desenhar_rosto_manual(frame_bgr, landmarks, width, height,
                                         emocao_ativa=emocao_ativa)
        else:
            if tempo_atual > TEMPO_CALIBRACAO and calibrado:
                sem_rosto += 1

        # ── Painéis ──────────────────────────────────────────────
        visual.desenhar_painel_dados(frame_bgr,
                                     p_esq_x, p_esq_y, p_dir_x, p_dir_y,
                                     eye_esq, eye_dir,
                                     brow_esq, brow_dir,
                                     mouth_w, mouth_h,
                                     pupil_ex, pupil_ey, pupil_dx, pupil_dy,
                                     pitch, yaw, roll)
        visual.desenhar_historico(frame_bgr)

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
        dados.salvar_linha(arquivo_csv_teste, dados_linha)

        # ── Exibição ─────────────────────────────────────────────
        if not RODAR_RAPIDO or frame_count % MOSTRAR_CADA == 0:
            cv2.imshow(f'MODO TESTE - {RODADA}', frame_bgr)
            espera = 1 if RODAR_RAPIDO else atraso_frame
            if cv2.waitKey(espera) & 0xFF == ord('q'):
                break

tempo_total = time.time() - inicio
cap.release()
cv2.destroyAllWindows()


# ═══════════════════════════════════════════════════════════════════
#  RESUMO DA RODADA (para comparar versões das regras)
# ═══════════════════════════════════════════════════════════════════
total = sum(emocoes_contagem.values())
linhas = [
    f"Rodada: {RODADA}",
    f"Vídeo: {os.path.basename(arquivo_video_teste)} ({frame_count} frames, {fps_video:.1f} fps)",
    f"Tempo de processamento: {tempo_total:.1f}s ({frame_count / tempo_total:.1f} fps)",
    f"Frames analisados após a calibração: {total}",
    f"Frames sem rosto detectado (após calibração): {sem_rosto}",
    "",
    "Emoção dominante por frame (após calibração):",
]
for emocao in ["confusao", "sono", "surpresa", "tedio", "neutro"]:
    n = emocoes_contagem.get(emocao, 0)
    pct = (n / total * 100) if total else 0.0
    rotulo = " (nenhuma emoção acima de 20%)" if emocao == "neutro" else ""
    linhas.append(f"  {emocao:<9}: {pct:5.1f}%  ({n} frames){rotulo}")

texto_resumo = "\n".join(linhas)
with open(arquivo_resumo, "w", encoding="utf-8") as f:
    f.write(texto_resumo + "\n")

print("\n" + texto_resumo)
print(f"\n✅ CSV:    {arquivo_csv_teste}")
print(f"✅ Resumo: {arquivo_resumo}")