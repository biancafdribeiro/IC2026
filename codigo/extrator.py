import cv2   # Biblioteca de visão computacional — usada para abrir e ler vídeos frame a frame
import os    # Manipulação de arquivos e pastas do sistema operacional


def extrair_frames(caminho_video, pasta_frames, intervalo=10):
    """
    Abre um vídeo gravado e salva 1 frame a cada 'intervalo' frames como imagem .jpg.

    Por que extrair frames?
    O vídeo completo é pesado e difícil de analisar manualmente. Ao extrair
    1 frame a cada 10 (~1 por segundo a 30fps), criamos um conjunto de imagens
    que representa visualmente a sessão inteira de forma compacta, útil para
    revisar expressões, validar a detecção e compor relatórios da IC.

    Parâmetros:
        caminho_video : caminho completo para o arquivo .mp4 gravado
        pasta_frames  : pasta onde as imagens .jpg serão salvas
        intervalo     : salva 1 frame a cada N frames (padrão: 10)
    """

    # Verifica se o arquivo de vídeo realmente existe antes de tentar abrir
    # Evita erros silenciosos caso a gravação tenha falhado
    if not os.path.exists(caminho_video):
        print(f"⚠️ Vídeo não encontrado: {caminho_video}")
        return 0

    # Cria a pasta de destino se ainda não existir
    # exist_ok=True evita erro caso a pasta já exista de uma sessão anterior
    os.makedirs(pasta_frames, exist_ok=True)

    # Abre o arquivo de vídeo para leitura frame a frame
    cap = cv2.VideoCapture(caminho_video)
    if not cap.isOpened():
        print(f"⚠️ Não foi possível abrir o vídeo: {caminho_video}")
        return 0

    # Lê metadados do vídeo para exibir informações no terminal
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # Total de frames no vídeo
    fps          = cap.get(cv2.CAP_PROP_FPS)               # Taxa de frames por segundo

    frames_salvos = 0   # Contador de imagens salvas
    frame_atual   = 0   # Contador do frame sendo processado no momento

    print(f"\n🎬 Extraindo frames de: {os.path.basename(caminho_video)}")
    print(f"   Total de frames: {total_frames} | FPS: {fps:.1f} | Intervalo: 1 a cada {intervalo}")

    # Loop que percorre todos os frames do vídeo um por um
    while True:
        sucesso, frame = cap.read()   # Lê o próximo frame
        if not sucesso:
            break   # Encerra quando o vídeo acabar ou ocorrer erro de leitura

        # Salva apenas os frames cujo índice é múltiplo do intervalo
        # Ex: intervalo=10 → salva frames 0, 10, 20, 30...
        if frame_atual % intervalo == 0:

            # Nome do arquivo com o índice do frame com 6 dígitos zerados à esquerda
            # Ex: frame_000000.jpg, frame_000010.jpg, frame_000020.jpg
            # O zero-padding garante que os arquivos fiquem em ordem correta no explorador
            nome_arquivo = os.path.join(pasta_frames, f"frame_{frame_atual:06d}.jpg")

            # Salva o frame como imagem JPEG no disco
            cv2.imwrite(nome_arquivo, frame)
            frames_salvos += 1

        frame_atual += 1

    # Libera o arquivo de vídeo da memória
    cap.release()

    print(f"✅ {frames_salvos} frames salvos em: {pasta_frames}")
    return frames_salvos   # Retorna a quantidade de imagens geradas