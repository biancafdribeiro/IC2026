import cv2
import mediapipe as mp
import numpy as np
import time

# Importando os seus módulos personalizados!
import calculos
import dados
import visual

print("=== SISTEMA DE COLETA MULTIMODAL ===")
nome_aluno = input("Digite o nome ou ID do aluno (ex: aluno_01): ").strip()

arquivo_perfil = f"perfil_{nome_aluno}.json"
arquivo_csv = f"dados_{nome_aluno}.csv"

TEMPO_CALIBRACAO = 10
coleta_temporaria = []
calibrado = False

# Configura arquivos base
dados.criar_planilha(arquivo_csv)
ponto_zero = dados.carregar_perfil(arquivo_perfil)

if ponto_zero:
    calibrado = True
    print(f"✅ Perfil de '{nome_aluno}' encontrado! Carregando estado neutro...")
else:
    print(f"⚠️ Perfil novo. Prepare o aluno '{nome_aluno}' para calibração.")

mp_holistic = mp.solutions.holistic
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(3, 1280)
cap.set(4, 720)

frame_count = 0
tempo_inicial = time.time()

with mp_holistic.Holistic(refine_face_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        sucesso, frame = cap.read()
        if not sucesso: continue

        frame_count += 1
        tempo_atual = round(time.time() - tempo_inicial, 2)
        height, width, _ = frame.shape
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultados = holistic.process(frame_rgb)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        cam_matrix = np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]], dtype="double")

        p_esq_x, p_esq_y, p_dir_x, p_dir_y = 0, 0, 0, 0
        eye_esq, eye_dir, brow_esq, brow_dir, mouth_w, mouth_h = 0, 0, 0, 0, 0, 0
        pitch, yaw, roll = 0, 0, 0
        pupil_ex, pupil_ey, pupil_dx, pupil_dy = 0, 0, 0, 0

        # --- 1. PROCESSAMENTO DE OMBROS (Chamando modulo visual) ---
        if resultados.pose_landmarks:
            p = resultados.pose_landmarks.landmark
            p_esq_x, p_esq_y = p[11].x, p[11].y
            p_dir_x, p_dir_y = p[12].x, p[12].y
            visual.desenhar_corpo_limpo(frame_bgr, resultados.pose_landmarks, width, height)

        # --- 2. PROCESSAMENTO DE MÃOS ---
        visual.desenhar_maos(frame_bgr, resultados.left_hand_landmarks, resultados.right_hand_landmarks)

        # --- 3. PROCESSAMENTO DO ROSTO ---
        if resultados.face_landmarks:
            landmarks = resultados.face_landmarks.landmark
            marcos = calculos.MARCOS # Importando do módulo cálculos
            
            ref_esq = landmarks[marcos['LADO_ROSTO_ESQ']]
            ref_dir = landmarks[marcos['LADO_ROSTO_DIR']]

            eye_esq = calculos.calcular_distancia_normalizada(landmarks[marcos['OLHO_ESQ_CIMA']], landmarks[marcos['OLHO_ESQ_BAIXO']], ref_esq, ref_dir)
            eye_dir = calculos.calcular_distancia_normalizada(landmarks[marcos['OLHO_DIR_CIMA']], landmarks[marcos['OLHO_DIR_BAIXO']], ref_esq, ref_dir)
            brow_esq = calculos.calcular_distancia_normalizada(landmarks[marcos['SOBRANCELHA_ESQ']], landmarks[marcos['OLHO_ESQ_CIMA']], ref_esq, ref_dir)
            brow_dir = calculos.calcular_distancia_normalizada(landmarks[marcos['SOBRANCELHA_DIR']], landmarks[marcos['OLHO_DIR_CIMA']], ref_esq, ref_dir)
            mouth_w = calculos.calcular_distancia_normalizada(landmarks[marcos['BOCA_DIR']], landmarks[marcos['BOCA_ESQ']], ref_esq, ref_dir)
            mouth_h = calculos.calcular_distancia_normalizada(landmarks[marcos['BOCA_BAIXO']], landmarks[marcos['BOCA_CIMA']], ref_esq, ref_dir)

            pupil_ex, pupil_ey = landmarks[marcos['PUPILA_ESQ']].x, landmarks[marcos['PUPILA_ESQ']].y
            pupil_dx, pupil_dy = landmarks[marcos['PUPILA_DIR']].x, landmarks[marcos['PUPILA_DIR']].y

            # Calibração Temporal
            if not calibrado:
                if tempo_atual <= TEMPO_CALIBRACAO:
                    coleta_temporaria.append([eye_esq, eye_dir, brow_esq, brow_dir, mouth_w, mouth_h])
                    visual.desenhar_barra_calibracao(frame_bgr, tempo_atual, TEMPO_CALIBRACAO)
                else:
                    if len(coleta_temporaria) > 0:
                        matriz = np.array(coleta_temporaria)
                        mediana = np.median(matriz, axis=0)
                        ponto_zero = {
                            "eye_esq": mediana[0], "eye_dir": mediana[1],
                            "brow_esq": mediana[2], "brow_dir": mediana[3],
                            "mouth_w": mediana[4], "mouth_h": mediana[5]
                        }
                        dados.salvar_perfil(arquivo_perfil, ponto_zero)
                        calibrado = True
                        print(f"✅ Calibração concluída em exatos 10 segundos! ({len(coleta_temporaria)} frames salvos).")
            
            elif calibrado and ponto_zero is not None:
                visual.exibir_desvios(frame_bgr, mouth_h, ponto_zero["mouth_h"], brow_esq, ponto_zero["brow_esq"], eye_esq, ponto_zero["eye_esq"])

            # Head Pose (Setinha do Nariz)
            image_points = np.array([[landmarks[marcos['NARIZ']].x * width, landmarks[marcos['NARIZ']].y * height], [landmarks[marcos['QUEIXO']].x * width, landmarks[marcos['QUEIXO']].y * height], [landmarks[marcos['CANTO_OLHO_ESQ']].x * width, landmarks[marcos['CANTO_OLHO_ESQ']].y * height], [landmarks[marcos['CANTO_OLHO_DIR']].x * width, landmarks[marcos['CANTO_OLHO_DIR']].y * height], [landmarks[marcos['BOCA_ESQ']].x * width, landmarks[marcos['BOCA_ESQ']].y * height], [landmarks[marcos['BOCA_DIR']].x * width, landmarks[marcos['BOCA_DIR']].y * height]], dtype="double")
            model_points = np.array([(0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0), (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)])
            _, rvec, tvec = cv2.solvePnP(model_points, image_points, cam_matrix, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
            rmat, _ = cv2.Rodrigues(rvec)
            _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(cv2.hconcat((rmat, tvec)))
            pitch, yaw, roll = euler_angles[0, 0], euler_angles[1, 0], euler_angles[2, 0]

            imgpts = calculos.draw_head_pose_vector(frame_bgr, rvec, tvec, cam_matrix)
            nose_2d = (int(landmarks[marcos['NARIZ']].x * width), int(landmarks[marcos['NARIZ']].y * height))
            cv2.line(frame_bgr, nose_2d, (int(imgpts[2].ravel()[0]), int(imgpts[2].ravel()[1])), (255, 0, 0), 3)

            # Chama o seu desenho de contorno manual!
            visual.desenhar_rosto_manual(frame_bgr, landmarks, width, height)

        # --- 4. SALVAMENTO CONTÍNUO ---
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
        
        # Manda para o módulo de dados salvar!
        dados.salvar_linha(arquivo_csv, dados_linha)

        cv2.imshow(f'Coletor IC - Analisando: {nome_aluno}', frame_bgr)
        if cv2.waitKey(5) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
print(f"Experimento finalizado! Dados de {nome_aluno} salvos.")