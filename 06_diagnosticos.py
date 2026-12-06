"""Diagnósticos complementares dos Artigos 2 e 3 (pedidos da banca).

- Frequências das variáveis binárias (PCap e Pand).
- Correlações com significância: Pearson abaixo da diagonal e Spearman acima.
- Teste de Mundlak (Hausman robusto): MQO agrupado com as médias por banco dos
  regressores que variam no tempo e erros agrupados por banco e trimestre;
  H0: médias conjuntamente nulas (efeitos aleatórios consistentes).
- RESET de Ramsey com erros agrupados (potências 2 e 3 dos valores ajustados).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import linear_reset

from comum import (AMOSTRA, CONTROLES, ENTIDADE, MACRO, RESULTADOS_DIR, carregar,
                   grupos_mqo, salvar_texto, winsorizar)

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


def estrelas(p):
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def correlacoes(d, cols, nome):
    n = len(cols)
    tab = pd.DataFrame("", index=cols, columns=cols)
    for i in range(n):
        tab.iloc[i, i] = "1,00"
        for j in range(n):
            if i == j:
                continue
            a, b = d[cols[i]], d[cols[j]]
            r, p = stats.pearsonr(a, b) if i > j else stats.spearmanr(a, b)
            tab.iloc[i, j] = f"{r:.2f}".replace(".", ",") + estrelas(p)
    tab.to_csv(f"{RESULTADOS_DIR}/{nome}_correlacoes_{AMOSTRA}.csv", sep=";")
    log(f"\nCorrelações ({nome}): Pearson abaixo da diagonal, Spearman acima\n", tab.to_string())


def frequencias(d, nome):
    for v in ["PCap", "Pand"]:
        k = int(d[v].sum())
        log(f"{nome} | {v} = 1: {k:,} obs. ({k / len(d):.2%}) | = 0: {len(d) - k:,} obs.")
    log(f"{nome} | bancos com PCap = 1: {d.loc[d.PCap == 1, ENTIDADE].nunique()} de "
        f"{d[ENTIDADE].nunique()}")


def mundlak_reset(d, regs, nome):
    variam = [r for r in regs if r != "PCap"]
    medias = d.groupby(ENTIDADE)[variam].transform("mean").add_prefix("media_")
    X = sm.add_constant(pd.concat([d[regs], medias], axis=1))
    g = grupos_mqo(d)
    m = sm.OLS(d["ROE"], X).fit(cov_type="cluster", cov_kwds={"groups": g})
    R = np.zeros((len(variam), X.shape[1]))
    for k, c in enumerate(medias.columns):
        R[k, list(X.columns).index(c)] = 1
    w = m.wald_test(R, scalar=True)
    log(f"\n{nome} | Mundlak (H0: médias por banco nulas): chi2({len(variam)}) = "
        f"{float(w.statistic):.2f} | p = {float(w.pvalue):.4f}")
    base = sm.OLS(d["ROE"], sm.add_constant(d[regs])).fit(cov_type="cluster", cov_kwds={"groups": g})
    r = linear_reset(base, power=3, test_type="fitted", use_f=False,
                     cov_type="cluster", cov_kwds={"groups": g})
    log(f"{nome} | RESET com erros agrupados (potências 2 e 3): chi2(2) = "
        f"{float(r.statistic):.2f} | p = {float(r.pvalue):.4f}")
    rf = linear_reset(base, power=3, test_type="fitted", use_f=True)
    log(f"{nome} | RESET clássico (F): F = {float(rf.fvalue):.2f} | p = {float(rf.pvalue):.4f}")


# ---- Artigo 2
VARS2 = ["ROE", "PCap"] + MACRO + CONTROLES
d2 = winsorizar(carregar(VARS2))
d2["PCap*TJur"] = d2["PCap"] * d2["TJur"]
d2["PCap*PIB"] = d2["PCap"] * d2["PIB"]
log(f"Amostra: {AMOSTRA}")
frequencias(d2, "Artigo 2")
correlacoes(d2, VARS2, "artigo2")
mundlak_reset(d2, ["PCap", "TJur", "PIB", "PCap*TJur", "PCap*PIB"] + CONTROLES, "Artigo 2")

# ---- Artigo 3
VARS3 = ["ROE", "ROE_lag", "PCap"] + MACRO + CONTROLES
d3 = winsorizar(carregar(VARS3))
d3["PCap*ROE_lag"] = d3["PCap"] * d3["ROE_lag"]
for m in ["TJur", "PIB"]:
    d3[f"{m}*ROE_lag"] = d3[m] * d3["ROE_lag"]
    d3[f"{m}*PCap*ROE_lag"] = d3[m] * d3["PCap"] * d3["ROE_lag"]
frequencias(d3, "Artigo 3")
correlacoes(d3, VARS3, "artigo3")
base3 = MACRO + ["PCap"] + CONTROLES
mundlak_reset(d3, ["ROE_lag", "PCap*ROE_lag"] + base3, "Artigo 3 - Modelo 1")
mundlak_reset(d3, ["ROE_lag", "PCap*ROE_lag", "TJur*ROE_lag", "PIB*ROE_lag",
                   "TJur*PCap*ROE_lag", "PIB*PCap*ROE_lag"] + base3, "Artigo 3 - Modelo 2")

salvar_texto(f"diagnosticos_{AMOSTRA}.txt", "\n".join(saida))
