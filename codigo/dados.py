import csv    # Módulo nativo do Python para leitura e escrita de arquivos CSV
import json   # Módulo nativo do Python para leitura e escrita de arquivos JSON
import os     # Manipulação de arquivos e pastas do sistema operacional


def criar_planilha(arquivo_csv):
    """
    Cria o arquivo CSV da sessão e escreve a linha de cabeçalho com os nomes das colunas.
    Deve ser chamada UMA vez no início de cada sessão, antes do loop principal.

    Por que CSV?
    O formato CSV (valores separados por ponto e vírgula neste projeto) é amplamente
    compatível com Excel, Python (pandas), R e outras ferramentas de análise de dados,
    tornando os dados coletados facilmente utilizáveis em análises estatísticas da IC.

    O separador é ';' (ponto e vírgula) em vez de ',' (vírgula) porque o Excel
    brasileiro usa vírgula como separador decimal — usar ';' evita conflito.

    encoding='utf-8-sig' adiciona um marcador invisível (BOM) no início do arquivo
    que faz o Excel reconhecer automaticamente a codificação UTF-8 e exibir
    acentos e caracteres especiais corretamente.
    """
    cabecalho = [
        'Frame', 'Tempo',                                    # Identificação temporal do frame
        'OmbroEsq_X', 'OmbroEsq_Y',                         # Posição do ombro esquerdo (normalizada 0-1)
        'OmbroDir_X', 'OmbroDir_Y',                         # Posição do ombro direito  (normalizada 0-1)
        'Eye_Ratio_Esq', 'Eye_Ratio_Dir',                   # Abertura dos olhos (razão normalizada)
        'Brow_Ratio_Esq', 'Brow_Ratio_Dir',                 # Altura das sobrancelhas (razão normalizada)
        'Mouth_Ratio_W', 'Mouth_Ratio_H',                   # Largura e altura da boca (razão normalizada)
        'Pupil_X_Esq', 'Pupil_Y_Esq',                      # Posição da pupila esquerda (normalizada 0-1)
        'Pupil_X_Dir', 'Pupil_Y_Dir',                      # Posição da pupila direita  (normalizada 0-1)
        'Head_Pitch', 'Head_Yaw', 'Head_Roll'               # Ângulos de orientação da cabeça em graus
    ]

    # mode='w' abre para escrita — cria o arquivo se não existir, apaga se já existir
    # newline='' é necessário no Windows para evitar linhas em branco extras entre registros
    with open(arquivo_csv, mode='w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(cabecalho)   # Escreve a linha de cabeçalho


def salvar_linha(arquivo_csv, dados_linha):
    """
    Adiciona uma linha de dados ao CSV existente.
    Chamada a cada frame do loop principal — grava os dados em tempo real
    para evitar perda de informação caso o programa seja encerrado abruptamente.

    Por que abrir e fechar o arquivo a cada frame (mode='a')?
    mode='a' (append) abre o arquivo, escreve a linha e fecha imediatamente.
    Isso garante que os dados sejam persistidos no disco frame a frame,
    ao custo de um pequeno overhead de I/O. Para sessões de IC (minutos),
    esse overhead é insignificante e a segurança dos dados compensa.
    """
    # mode='a' = append — adiciona ao final sem apagar o conteúdo existente
    with open(arquivo_csv, mode='a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(dados_linha)   # Escreve a lista de valores como uma linha


def carregar_perfil(arquivo_perfil):
    """
    Tenta carregar o perfil de calibração de um aluno salvo em JSON.
    Retorna o dicionário com o ponto zero se o arquivo existir,
    ou None se o aluno ainda não tiver sido calibrado.

    O retorno None é usado no main.py para decidir se precisa
    iniciar a calibração ou pode pular direto para a coleta.
    """
    if os.path.exists(arquivo_perfil):
        with open(arquivo_perfil, 'r') as f:
            return json.load(f)   # Desserializa o JSON para um dicionário Python
    return None   # Perfil não encontrado — aluno novo ou JSON deletado para recalibrar


def salvar_perfil(arquivo_perfil, ponto_zero):
    """
    Salva o ponto zero de calibração do aluno em um arquivo JSON.
    Chamada uma única vez ao final dos 10 segundos de calibração.

    O JSON armazena um dicionário com 6 valores (razões normalizadas do rosto neutro):
    {
        "eye_esq": 0.12345,   abertura do olho esquerdo no neutro
        "eye_dir": 0.12345,   abertura do olho direito no neutro
        "brow_esq": 0.23456,  altura da sobrancelha esquerda no neutro
        "brow_dir": 0.23456,  altura da sobrancelha direita no neutro
        "mouth_w": 0.34567,   largura da boca no neutro
        "mouth_h": 0.01234    altura da boca no neutro (quase fechada)
    }

    Por que JSON e não CSV para o perfil?
    O perfil é um dado estruturado com chaves nomeadas, não uma tabela.
    JSON representa isso de forma natural e é fácil de ler/editar manualmente
    se necessário (ex: para inspecionar ou corrigir uma calibração ruim).
    """
    with open(arquivo_perfil, 'w') as f:
        json.dump(ponto_zero, f)   # Serializa o dicionário Python para JSON no arquivo