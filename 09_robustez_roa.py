"""Robustez do Artigo 3 com o ROA como métrica alternativa de persistência.

O ROE da base é o lucro do trimestre anualizado sobre o PL do trimestre
anterior (LL x 4 / PL_lag). Como ALA = ativo / PL, o ROA no mesmo padrão
(LL x 4 / ativo_lag) é ROE / ALA_lag. A defasagem do ROA só é usada quando o
trimestre anterior é consecutivo. Reestima por efeitos fixos (erros agrupados
por banco e por trimestre) os Modelos 1 e 2 do Artigo 3 com ROA e ROA_lag no
lugar de ROE e ROE_lag. Os modelos principais e as tabelas da tese não mudam.
"""
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS

from comum import (AMOSTRA, CONTROLES, COV_PAINEL, ENTIDADE, MACRO, RESULTADOS_DIR, TCB_BANCOS,
                   TEMPO, WINSOR, indice_trimestre, painel, salvar_texto, winsorizar)
from config import BASE_FINAL

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


# O ROA e sua defasagem são calculados na base completa (antes de remover
# faltantes), como o ROE_lag do ETL, para que a defasagem não dependa de o
# trimestre anterior ter todos os controles.
b = pd.read_parquet(BASE_FINAL)
if AMOSTRA == "bancos":
    b = b[b["Tcb"].isin(TCB_BANCOS)]
b = b.dropna(subset=[ENTIDADE, TEMPO]).sort_values([ENTIDADE, TEMPO])
g = b.groupby(ENTIDADE)
consec = (indice_trimestre(b[TEMPO]) - indice_trimestre(g[TEMPO].shift())) == 1
b["ROA"] = b["ROE"] / g["ALA"].shift().where(consec)
b["ROA_lag"] = b.groupby(ENTIDADE)["ROA"].shift().where(consec)
d = b.dropna(subset=["ROA", "ROA_lag", "PCap"] + MACRO + CONTROLES).copy()
d["PCap"] = d["PCap"].astype(int)
d["Pand"] = d["Pand"].astype(int)
d = winsorizar(d, colunas=WINSOR + ["ROA", "ROA_lag"])
d["PCap*ROA_lag"] = d["PCap"] * d["ROA_lag"]
for m in MACRO:
    d[f"{m}*ROA_lag"] = d[m] * d["ROA_lag"]
    d[f"{m}*PCap*ROA_lag"] = d[m] * d["PCap"] * d["ROA_lag"]
dp = painel(d)
log(f"Amostra ROA: n = {len(d):,} | bancos = {d[ENTIDADE].nunique()} | "
    f"correlação ROE x ROA = {d['ROE'].corr(d['ROA']):.2f}")

ESPEC = {
    "Modelo 1": ["ROA_lag", "PCap*ROA_lag"] + MACRO + CONTROLES,
    "Modelo 2": ["ROA_lag", "PCap*ROA_lag", "TJur*ROA_lag", "PIB*ROA_lag",
                 "TJur*PCap*ROA_lag", "PIB*PCap*ROA_lag"] + MACRO + CONTROLES,
}
linhas = []
for nome, regs in ESPEC.items():
    r = PanelOLS(dp["ROA"], sm.add_constant(dp[regs]), entity_effects=True,
                 drop_absorbed=True).fit(**COV_PAINEL)
    log(f"\n===== {nome} (EF, ROA) | R2 within = {r.rsquared_within:.3f} =====")
    for k in regs:
        log(f"  {k:>20} = {r.params[k]:.4f} (EP = {r.std_errors[k]:.4f}; p = {r.pvalues[k]:.3f})")
        linhas.append({"modelo": nome, "variavel": k, "coef": r.params[k],
                       "ep": r.std_errors[k], "p": r.pvalues[k]})

pd.DataFrame(linhas).round(4).to_csv(f"{RESULTADOS_DIR}/robustez_roa_{AMOSTRA}.csv",
                                     sep=";", decimal=",", index=False)
salvar_texto(f"robustez_roa_{AMOSTRA}.txt", "\n".join(saida))
