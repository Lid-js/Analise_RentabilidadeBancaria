"""Robustez por segmento prudencial (S1 a S5, Res. CMN 4.553/2017).

O segmento (Sr) só existe no cadastro do IF.data a partir de 2017. Para usar
o período inteiro, o segmento é estimado em cada trimestre pelos limites da
própria resolução, aplicados à razão entre o ativo total do banco e o PIB
nominal dos últimos quatro trimestres: S1 >= 10%, S2 de 1% a 10%, S3 de 0,1%
a 1% e S4 abaixo de 0,1%. De 2017 em diante, a regra é comparada com o Sr
oficial (a norma usa a exposição total e a atividade internacional, não só o
ativo). S1 e S2 são reunidos porque têm poucos bancos. Não há S5 entre os
bancos (B1, B2 e B4), de modo que a amostra "sem S5" coincide com a
principal.

Para cada grupo, reestima por efeitos fixos (erros agrupados por banco e por
trimestre) o modelo do Artigo 2 e os Modelos 1 e 2 do Artigo 3. Também
reestima a amostra completa só de 2017 em diante.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

from comum import (AMOSTRA, CONTROLES, COV_PAINEL, ENTIDADE, MACRO, RESULTADOS_DIR,
                   carregar, painel, salvar_texto, winsorizar)

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


def grupo(seg):
    return {"S1": "S1-S2", "S2": "S1-S2"}.get(seg, seg)


def ef(d, y, regs):
    dp = painel(d)
    regs = [c for c in regs if dp[c].nunique() > 1]   # ex.: Pand antes de 2017
    X = sm.add_constant(dp[regs])
    return PanelOLS(dp[y], X, entity_effects=True, drop_absorbed=True).fit(**COV_PAINEL)


ESPEC = {
    "A2": (["ROE", "PCap"] + MACRO + CONTROLES,
           ["TJur", "PIB", "PCap*TJur", "PCap*PIB"] + CONTROLES,
           ["TJur", "PIB", "PCap*TJur", "PCap*PIB"]),
    "A3_M1": (["ROE", "ROE_lag", "PCap"] + MACRO + CONTROLES,
              ["ROE_lag", "PCap*ROE_lag"] + MACRO + CONTROLES,
              ["ROE_lag", "PCap*ROE_lag"]),
    "A3_M2": (["ROE", "ROE_lag", "PCap"] + MACRO + CONTROLES,
              ["ROE_lag", "PCap*ROE_lag", "TJur*ROE_lag", "PIB*ROE_lag",
               "TJur*PCap*ROE_lag", "PIB*PCap*ROE_lag"] + MACRO + CONTROLES,
              ["TJur*ROE_lag", "PIB*ROE_lag", "TJur*PCap*ROE_lag", "PIB*PCap*ROE_lag"]),
}

linhas = []
for nome, (obrig, regs, chave) in ESPEC.items():
    d = carregar(obrig + ["PIB_Trim_R$_mi"])
    # Classificação com o ativo sem winsorização; depois winsoriza e monta as interações
    pib12 = d.groupby("AnoMes")["PIB_Trim_R$_mi"].first().sort_index().rolling(4).sum() * 1e6
    razao = np.exp(d["Tam"]) / d["AnoMes"].map(pib12)
    d["Grupo"] = pd.cut(razao, [0, 0.001, 0.01, np.inf], labels=["S4", "S3", "S1-S2"],
                        right=False).astype(str)
    d = winsorizar(d)
    for a, b in [("PCap", "TJur"), ("PCap", "PIB")]:
        d[f"{a}*{b}"] = d[a] * d[b]
    if "ROE_lag" in d:
        d["PCap*ROE_lag"] = d["PCap"] * d["ROE_lag"]
        for m in MACRO:
            d[f"{m}*ROE_lag"] = d[m] * d["ROE_lag"]
            d[f"{m}*PCap*ROE_lag"] = d[m] * d["PCap"] * d["ROE_lag"]
    if nome == "A2":
        log(f"Amostra: {AMOSTRA} | segmento estimado por trimestre (ativo / PIB de 12 meses)\n",
            d.groupby("Grupo").agg(obs=("ROE", "size"), bancos=(ENTIDADE, "nunique"),
                                   publicos=("PCap", lambda x: d.loc[x.index]
                                             .loc[x == 1, ENTIDADE].nunique())))
        log(f"Observações em S5: {(d['Sr'] == 'S5').sum()}")
        v = d[(d["AnoMes"] >= 201703) & d["Sr"].notna()]
        acerto = (v["Sr"].map(grupo) == v["Grupo"]).mean()
        log(f"Concordância com o Sr oficial (2017+, S1-S2/S3/S4): {acerto:.1%}\n",
            pd.crosstab(v["Sr"], v["Grupo"]))
    recortes = [("Total", d), ("2017+ (Sr do trimestre)", d[d["AnoMes"] >= 201703])]
    recortes += [(g, d[d["Grupo"] == g]) for g in ["S1-S2", "S3", "S4"]]
    for rot, dd in recortes:
        r = ef(dd, "ROE", regs)
        lin = {"Especificacao": nome, "Recorte": rot, "obs": int(r.nobs),
               "bancos": dd[ENTIDADE].nunique(),
               "publicos": dd.loc[dd.PCap == 1, ENTIDADE].nunique()}
        for c in chave:
            if c in r.params:
                lin[c] = r.params[c]
                lin[f"p_{c}"] = r.pvalues[c]
        linhas.append(lin)
        txt = " | ".join(f"{c} = {r.params[c]:.4f} (p = {r.pvalues[c]:.3f})"
                         for c in chave if c in r.params)
        log(f"{nome:<6} {rot:<24} n = {int(r.nobs):>6} | bancos = {lin['bancos']:>3} | "
            f"públicos = {lin['publicos']:>2} | {txt}")
    log("")

pd.DataFrame(linhas).round(4).to_csv(f"{RESULTADOS_DIR}/segmentos_{AMOSTRA}.csv",
                                     sep=";", decimal=",", index=False)
log("Grupos com poucos bancos (S1-S2) têm erros agrupados menos confiáveis.")
salvar_texto(f"segmentos_{AMOSTRA}.txt", "\n".join(saida))

