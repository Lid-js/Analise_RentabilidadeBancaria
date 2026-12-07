"""Robustez à inflação (IPCA acumulado em 12 meses) como controle adicional.

Reestima por efeitos fixos (erros agrupados por banco e por trimestre) o
modelo do Artigo 2 e os Modelos 1 e 2 do Artigo 3, sem e com o IPCA de 12
meses (IPCA_12m_Pct, SGS 433, da base do ETL), e calcula a correlação com a
Selic e os VIFs. Os modelos principais e as tabelas da tese não mudam.
"""
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS
from statsmodels.stats.outliers_influence import variance_inflation_factor

from comum import (AMOSTRA, CONTROLES, COV_PAINEL, MACRO, RESULTADOS_DIR, carregar,
                   painel, salvar_texto, winsorizar)

INFL = "IPCA_12m_Pct"

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


ESPEC = {
    "Artigo 2": (["ROE", "PCap"] + MACRO + CONTROLES,
                 ["TJur", "PIB", "PCap*TJur", "PCap*PIB"] + CONTROLES,
                 ["TJur", "PIB", "PCap*TJur", "PCap*PIB"]),
    "Artigo 3 - Modelo 1": (["ROE", "ROE_lag", "PCap"] + MACRO + CONTROLES,
                            ["ROE_lag", "PCap*ROE_lag"] + MACRO + CONTROLES,
                            ["ROE_lag", "PCap*ROE_lag", "TJur", "PIB"]),
    "Artigo 3 - Modelo 2": (["ROE", "ROE_lag", "PCap"] + MACRO + CONTROLES,
                            ["ROE_lag", "PCap*ROE_lag", "TJur*ROE_lag", "PIB*ROE_lag",
                             "TJur*PCap*ROE_lag", "PIB*PCap*ROE_lag"] + MACRO + CONTROLES,
                            ["TJur*ROE_lag", "PIB*ROE_lag", "TJur*PCap*ROE_lag",
                             "PIB*PCap*ROE_lag"]),
}

linhas = []
for nome, (obrig, regs, chave) in ESPEC.items():
    d = winsorizar(carregar(obrig + [INFL]))
    d["PCap*TJur"] = d["PCap"] * d["TJur"]
    d["PCap*PIB"] = d["PCap"] * d["PIB"]
    if "ROE_lag" in d:
        d["PCap*ROE_lag"] = d["PCap"] * d["ROE_lag"]
        for m in MACRO:
            d[f"{m}*ROE_lag"] = d[m] * d["ROE_lag"]
            d[f"{m}*PCap*ROE_lag"] = d[m] * d["PCap"] * d["ROE_lag"]
    dp = painel(d)
    log(f"\n===== {nome} | n = {len(d):,} | correlação Selic x IPCA 12m = "
        f"{d['TJur'].corr(d[INFL]):.2f} =====")
    for rot, rr in [("sem IPCA", regs), ("com IPCA", regs + [INFL])]:
        r = PanelOLS(dp["ROE"], sm.add_constant(dp[rr]), entity_effects=True,
                     drop_absorbed=True).fit(**COV_PAINEL)
        ks = chave + ([INFL] if INFL in rr else [])
        log(f"  {rot}: " + " | ".join(f"{k} = {r.params[k]:.4f} (p = {r.pvalues[k]:.3f})"
                                      for k in ks))
        for k in ks:
            linhas.append({"modelo": nome, "versao": rot, "variavel": k,
                           "coef": r.params[k], "ep": r.std_errors[k], "p": r.pvalues[k]})
    X = sm.add_constant(d[regs + [INFL]])
    vifs = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns)
            if c in ("TJur", "PIB", INFL)}
    log("  VIF: " + " | ".join(f"{k} = {v:.2f}" for k, v in vifs.items()))

pd.DataFrame(linhas).round(4).to_csv(f"{RESULTADOS_DIR}/robustez_inflacao_{AMOSTRA}.csv",
                                     sep=";", decimal=",", index=False)
salvar_texto(f"robustez_inflacao_{AMOSTRA}.txt", "\n".join(saida))
