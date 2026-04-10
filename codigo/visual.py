import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_holistic = mp.solutions.holistic
mp_face_mesh = mp.solutions.face_mesh # <-- Adicionado para pegar mapas de Olho/Boca

def desenhar_barra_calibracao(frame_bgr, tempo_atual, tempo_total):
    prog = min(int((tempo_atual / tempo_total) * 100), 100)
    cv2.rectangle(frame_bgr, (300, 50), (900, 80), (50, 50, 50), -1)
    cv2.rectangle(frame_bgr, (300, 50), (300 + (prog * 6), 80), (0, 255, 0), -1)
    cv2.putText(frame_bgr, f"CALIBRANDO NEUTRO: {prog}%", (480, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def exibir_desvios(frame_bgr, mouth_h, pz_mouth_h, brow_esq, pz_brow_esq, eye_esq, pz_eye_esq):
    desvio_boca = round(mouth_h - pz_mouth_h, 4)
    cor_boca = (0, 0, 255) if desvio_boca > 0.05 else (0, 255, 0)
    cv2.putText(frame_bgr, f"Boca (Tedio): {desvio_boca}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor_boca, 2)

    desvio_sob = round(brow_esq - pz_brow_esq, 4)
    cor_sob = (0, 0, 255) if abs(desvio_sob) > 0.015 else (0, 255, 0)
    cv2.putText(frame_bgr, f"Sobrancelha (Confusao): {desvio_sob}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor_sob, 2)

    desvio_olho = round(eye_esq - pz_eye_esq, 4)
    cor_olho = (0, 0, 255) if desvio_olho < -0.015 else (0, 255, 0)
    cv2.putText(frame_bgr, f"Olho (Sono): {desvio_olho}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor_olho, 2)

def desenhar_corpo_limpo(frame_bgr, pose_landmarks, width, height):
    p = pose_landmarks.landmark
    for i in range(11, 33): 
        landmark = p[i]
        if landmark.visibility > 0.5:
            cx, cy = int(landmark.x * width), int(landmark.y * height)
            cv2.circle(frame_bgr, (cx, cy), 3, (0, 0, 255), -1)
    
    for conexao in mp_holistic.POSE_CONNECTIONS:
        pt1, pt2 = conexao
        if pt1 > 10 and pt2 > 10: 
            lm1, lm2 = p[pt1], p[pt2]
            if lm1.visibility > 0.5 and lm2.visibility > 0.5:
                cx1, cy1 = int(lm1.x * width), int(lm1.y * height)
                cx2, cy2 = int(lm2.x * width), int(lm2.y * height)
                cv2.line(frame_bgr, (cx1, cy1), (cx2, cy2), (255, 255, 255), 2)

def desenhar_maos(frame_bgr, left_hand_landmarks, right_hand_landmarks):
    if left_hand_landmarks:
        mp_drawing.draw_landmarks(frame_bgr, left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
    if right_hand_landmarks:
        mp_drawing.draw_landmarks(frame_bgr, right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

def desenhar_rosto_manual(frame_bgr, landmarks, width, height):
    """Lógica da Geometria Esculpida"""
    
    # --- FUNÇÃO INTERNA PARA DESENHAR AS LINHAS ---
    def ligar_pontos(conexoes, cor, espessura=1):
        for p1, p2 in conexoes:
            x1, y1 = int(landmarks[p1].x * width), int(landmarks[p1].y * height)
            x2, y2 = int(landmarks[p2].x * width), int(landmarks[p2].y * height)
            cv2.line(frame_bgr, (x1, y1), (x2, y2), cor, espessura)

    # 1. Contorno Oval do Rosto (Fechando o ciclo copiando o ponto 10 pro final)
    contorno = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10]

    for i in range(len(contorno) - 1):
        p1, p2 = contorno[i], contorno[i + 1]
        x1, y1 = int(landmarks[p1].x * width), int(landmarks[p1].y * height)
        x2, y2 = int(landmarks[p2].x * width), int(landmarks[p2].y * height)
        cv2.line(frame_bgr, (x1, y1), (x2, y2), (255, 255, 255), 2)

    # 2. Olhos e Pupilas (Branco)
    ligar_pontos(mp_face_mesh.FACEMESH_LEFT_EYE, (255, 255, 255), 1)
    ligar_pontos(mp_face_mesh.FACEMESH_RIGHT_EYE, (255, 255, 255), 1)
    # índice central aproximado da íris (esquerda e direita)
    iris_left = [468, 469, 470, 471]
    iris_right = [473, 474, 475, 476]

    def desenhar_iris(indices, cor):
        xs = [landmarks[i].x * width for i in indices]
        ys = [landmarks[i].y * height for i in indices]
        cx, cy = int(sum(xs) / len(xs)), int(sum(ys) / len(ys))
        cv2.circle(frame_bgr, (cx, cy), 3, cor, -1)

    desenhar_iris(iris_left, (255, 255, 255))
    desenhar_iris(iris_right, (255, 255, 255))

    # 3. Sobrancelhas
    ligar_pontos(mp_face_mesh.FACEMESH_LEFT_EYEBROW, (235, 161, 52), 1)
    ligar_pontos(mp_face_mesh.FACEMESH_RIGHT_EYEBROW, (235, 161, 52), 1)

    # 4. Boca
    ligar_pontos(mp_face_mesh.FACEMESH_LIPS, (235, 161, 52), 2)

    # 5. Geometria Customizada (Testa, Nariz e Queixo)
    triangulos = [
        # Nariz (Ponta)
        (1, 4), (1, 19), (1, 275), (4, 19), (4, 275),
        # Queixo
        (152, 148), (152, 377), (148, 176), (377, 400)
    ]
    ligar_pontos(triangulos, (235, 161, 52), 1)