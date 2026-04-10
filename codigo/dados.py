import csv
import json
import os

def criar_planilha(arquivo_csv):
    cabecalho = [
        'Frame', 'Tempo',
        'OmbroEsq_X', 'OmbroEsq_Y', 'OmbroDir_X', 'OmbroDir_Y',
        'Eye_Ratio_Esq', 'Eye_Ratio_Dir',
        'Brow_Ratio_Esq', 'Brow_Ratio_Dir',
        'Mouth_Ratio_W', 'Mouth_Ratio_H',
        'Pupil_X_Esq', 'Pupil_Y_Esq', 'Pupil_X_Dir', 'Pupil_Y_Dir',
        'Head_Pitch', 'Head_Yaw', 'Head_Roll'
    ]
    with open(arquivo_csv, mode='w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(cabecalho)

def salvar_linha(arquivo_csv, dados_linha):
    with open(arquivo_csv, mode='a', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(dados_linha)

def carregar_perfil(arquivo_perfil):
    if os.path.exists(arquivo_perfil):
        with open(arquivo_perfil, 'r') as f:
            return json.load(f)
    return None

def salvar_perfil(arquivo_perfil, ponto_zero):
    with open(arquivo_perfil, 'w') as f:
        json.dump(ponto_zero, f)