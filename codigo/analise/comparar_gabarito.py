import os
import numpy as np
import pandas as pd
from collections import Counter, deque

# Arquivos na mesma pasta deste script (codigo\analise)
PASTA = os.path.dirname(os.path.abspath(__file__))
CSV_RESULTADO = os.path.join(PASTA, "resultado_regras_v3.csv")
CSV_GABARITO  = os.path.join(PASTA, "gabarito_teste.csv")

YAW_LIMITE = 20
TEMPO_CALIBRACAO = 3

def regras_facs(st, mouth_h, pz_mouth_h, mouth_w, pz_mouth_w,
                brow_esq, pz_brow_esq, eye_esq, pz_eye_esq, yaw):
    """Espelho de visual.exibir_desvios (versão FACS). Mantenha sincronizado."""
    st["bh"].append(mouth_h - pz_mouth_h)
    st["bw"].append(mouth_w - pz_mouth_w)
    st["sob"].append(brow_esq - pz_brow_esq)
    st["olho"].append(eye_esq - pz_eye_esq)
    dev_boca_h = float(np.mean(st["bh"]))
    dev_boca_w = float(np.mean(st["bw"]))
    dev_sob    = float(np.mean(st["sob"]))
    dev_olho   = float(np.mean(st["olho"]))

    sorriso    = dev_boca_w > 0.03
    boca_abre  = dev_boca_h > 0.05
    olho_fecha = dev_olho < -0.015
    olho_abre  = dev_olho > 0.005
    sobe_sob   = dev_sob > 0.015
    desce_sob  = dev_sob < -0.01

    conf = {"sono": 0.0, "tedio": 0.0, "confusao": 0.0, "surpresa": 0.0}

    surpresa_ativa = sobe_sob and olho_abre and boca_abre and not sorriso
    if surpresa_ativa:
        conf["surpresa"] = min((dev_sob - 0.015) / 0.05,
                               (dev_olho - 0.005) / 0.02,
                               (dev_boca_h - 0.05) / 0.03, 1.0)
    if olho_fecha and not sorriso and not surpresa_ativa:
        conf["sono"] = min((-dev_olho - 0.015) / 0.10, 1.0)
    if boca_abre and not sorriso and not olho_abre:
        conf["sono"] = max(conf["sono"], 0.8)
    if 0.015 < dev_boca_h <= 0.05 and not sorriso:
        conf["tedio"] = max(conf["tedio"], min((dev_boca_h - 0.015) / 0.035, 1.0))
    if -0.015 <= dev_olho < -0.005 and not surpresa_ativa:
        conf["tedio"] = max(conf["tedio"], min((-dev_olho - 0.005) / 0.010, 1.0))
    if desce_sob and not surpresa_ativa:
        c = min((-dev_sob - 0.01) / 0.05, 1.0)
        fator = max(0.0, 1.0 - max(0.0, abs(yaw) - 10) / 20.0)
        conf["confusao"] = c * fator

    melhor = max(conf, key=conf.get)
    return melhor if conf[melhor] > 0.2 else "neutro"

# ── 1. Ler resultado (medidas por frame) ──────────────────────────
df = pd.read_csv(CSV_RESULTADO, sep=";", decimal=",", encoding="utf-8-sig")
df["rosto"] = df["Eye_Ratio_Esq"] > 0          # sem rosto o teste grava zeros
colunas = {"eye_esq": "Eye_Ratio_Esq", "eye_dir": "Eye_Ratio_Dir",
           "brow_esq": "Brow_Ratio_Esq", "brow_dir": "Brow_Ratio_Dir",
           "mouth_w": "Mouth_Ratio_W", "mouth_h": "Mouth_Ratio_H"}

# ── 2. Reproduzir o ponto zero (mediana dos frames de calibração) ─
cal = df[(df["Tempo"] <= TEMPO_CALIBRACAO) & df["rosto"]]
pz = {k: float(np.median(cal[c])) for k, c in colunas.items()}
print(f"Ponto zero reproduzido com {len(cal)} frames:")
print({k: round(v, 5) for k, v in pz.items()})

# ── 3. Reaplicar as regras frame a frame (mesma ordem do teste) ───
# Buffers da visual começam zerados, como no teste original
estado = {k: deque([0.0] * 15, maxlen=15) for k in ["bh", "bw", "sob", "olho"]}
emocao_por_frame = {}
for _, r in df[df["Tempo"] > TEMPO_CALIBRACAO].iterrows():
    if not r["rosto"]:
        continue
    emocao_por_frame[int(r["Frame"])] = regras_facs(
        estado,
        r["Mouth_Ratio_H"], pz["mouth_h"],
        r["Mouth_Ratio_W"], pz["mouth_w"],
        r["Brow_Ratio_Esq"], pz["brow_esq"],
        r["Eye_Ratio_Esq"], pz["eye_esq"],
        r["Head_Yaw"],
    )

# ── 4. Gabarito: uma emoção por segundo (intervalo fim-1 .. fim) ──
gab = pd.read_csv(CSV_GABARITO, sep=";", decimal=",", encoding="utf-8-sig")

def sistema_no_intervalo(ini, fim):
    """Emoção mais frequente do sistema nos frames do intervalo."""
    sel = df[(df["Tempo"] > ini) & (df["Tempo"] <= fim)]
    labels = [emocao_por_frame.get(int(f), "sem_rosto") for f in sel["Frame"]]
    if not labels:
        return "sem_dados"
    return Counter(labels).most_common(1)[0][0]

linhas = []
for _, g in gab.iterrows():
    ini, fim = float(g["Tempo_inicio"]), float(g["Tempo_fim"])
    if fim <= TEMPO_CALIBRACAO:
        continue   # calibração não tem inferência
    linhas.append({
        "intervalo": f"{ini:.0f}-{fim:.0f}s",
        "gabarito": g["Estado"],
        "sistema": sistema_no_intervalo(ini, fim),
    })
res = pd.DataFrame(linhas)
res["acerto"] = res["gabarito"] == res["sistema"]

print("\n── Segundo a segundo ──")
print(res.to_string(index=False))

# ── 5. Métricas por estado ────────────────────────────────────────
print("\n── Por estado ──")
estados = ["confusao", "sono", "surpresa", "tedio", "neutro"]
print(f"{'estado':<10}{'acertos':>9}{'falsos+':>9}{'omissões':>10}")
for e in estados:
    acertos = ((res.gabarito == e) & (res.sistema == e)).sum()
    falsos  = ((res.gabarito != e) & (res.sistema == e)).sum()
    omissao = ((res.gabarito == e) & (res.sistema != e)).sum()
    print(f"{e:<10}{acertos:>9}{falsos:>9}{omissao:>10}")

print(f"\nAcurácia geral: {res.acerto.mean()*100:.1f}% ({res.acerto.sum()} de {len(res)} segundos)")

print("\n── Matriz de confusão (linhas = gabarito, colunas = sistema) ──")
print(pd.crosstab(res.gabarito, res.sistema).to_string())
