"""Artigo 3 da tese - Persistência da rentabilidade bancária (modelos de regressão).

Equação (1): ROE_it = b0 + b1 ROE_i,t-1 + b2 PCap*ROE_i,t-1 + controles + e_it
Equação (2): (1) + TJur*ROE_lag + PIB*ROE_lag + TJur*PCap*ROE_lag
             + PIB*PCap*ROE_lag + controles

Entre os controles entram TJur, PIB e PCap. A variante
"2b" acrescenta PCap*TJur e PCap*PIB, os termos de ordem inferior que faltam
para a interação tripla ser lida sem viés.

Estimador principal: efeitos fixos com erros agrupados por instituição e por
trimestre. O PCap isolado é absorvido pelo efeito fixo (quase nenhum banco muda
de controle), então sai do EF; PCap*ROE_lag e as demais interações ficam.
O modelo "assim" acrescenta ao Modelo 1 a dummy Neg (ROE_lag < 0) e Neg*ROE_lag,
para testar se prejuízos persistem de forma diferente de lucros.
Também roda MQO agrupado, efeitos aleatórios, Hausman e a robustez de
Goddard et al. (2011) (só ROE_lag; ROE_lag + PCap*ROE_lag).
"""
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import PanelOLS, RandomEffects

from comum import (AMOSTRA, CONTROLES, COV_PAINEL, ENTIDADE, MACRO, RESULTADOS_DIR,
                   carregar, grupos_mqo, hausman, painel, salvar_texto, winsorizar)

VARS = ["ROE", "ROE_lag", "PCap"] + MACRO + CONTROLES
BASE = MACRO + ["PCap"] + CONTROLES

MODELOS = {
    "1": ["ROE_lag", "PCap*ROE_lag"] + BASE,
    "2": ["ROE_lag", "PCap*ROE_lag", "TJur*ROE_lag", "PIB*ROE_lag",
          "TJur*PCap*ROE_lag", "PIB*PCap*ROE_lag"] + BASE,
    "2b": ["ROE_lag", "PCap*ROE_lag", "TJur*ROE_lag", "PIB*ROE_lag",
           "TJur*PCap*ROE_lag", "PIB*PCap*ROE_lag", "PCap*TJur", "PCap*PIB"] + BASE,
    "assim": ["ROE_lag", "PCap*ROE_lag", "Neg", "Neg*ROE_lag"] + BASE,
    "rob_a": ["ROE_lag"],
    "rob_b": ["ROE_lag", "PCap*ROE_lag"],
}

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


dados = carregar(VARS)
log(f"Amostra: {AMOSTRA} | observações: {len(dados):,} | "
    f"instituições: {dados[ENTIDADE].nunique():,} | públicas: "
    f"{dados.loc[dados.PCap == 1, ENTIDADE].nunique()}")
dados = winsorizar(dados)
log("\nDescritiva após winsorização\n", dados[VARS].describe().round(4).T)
log("\nCorrelação de Pearson\n", dados[VARS].corr().round(2))

dados["PCap*ROE_lag"] = dados["PCap"] * dados["ROE_lag"]
dados["TJur*ROE_lag"] = dados["TJur"] * dados["ROE_lag"]
dados["PIB*ROE_lag"] = dados["PIB"] * dados["ROE_lag"]
dados["TJur*PCap*ROE_lag"] = dados["TJur"] * dados["PCap"] * dados["ROE_lag"]
dados["PIB*PCap*ROE_lag"] = dados["PIB"] * dados["PCap"] * dados["ROE_lag"]
# Assimetria (parecer do Consórcio): ROE defasado negativo (prejuízo em t-1)
dados["Neg"] = (dados["ROE_lag"] < 0).astype(float)
dados["Neg*ROE_lag"] = dados["Neg"] * dados["ROE_lag"]
dados["PCap*TJur"] = dados["PCap"] * dados["TJur"]
dados["PCap*PIB"] = dados["PCap"] * dados["PIB"]

dp = painel(dados)
yp = dp["ROE"]
tabelas = []

def sem_pcap(regs):
    return [r for r in regs if r != "PCap"]


for nome, regs in MODELOS.items():
    Xp = sm.add_constant(dp[regs])
    Xp_fe = sm.add_constant(dp[sem_pcap(regs)])
    fe = PanelOLS(yp, Xp_fe, entity_effects=True, drop_absorbed=True).fit(**COV_PAINEL)
    log(f"\n===== Modelo {nome} - efeitos fixos, erros agrupados por instituição e trimestre "
        f"=====\n", fe.summary)
    tabelas.append(pd.DataFrame({f"EF_{nome}_coef": fe.params, f"EF_{nome}_ep": fe.std_errors,
                                 f"EF_{nome}_p": fe.pvalues}))
    if nome in ("1", "2"):
        X = sm.add_constant(dados[regs])
        ols = sm.OLS(dados["ROE"], X).fit(cov_type="cluster",
                                          cov_kwds={"groups": grupos_mqo(dados)})
        log(f"\n----- Modelo {nome} - MQO agrupado, erros agrupados -----\n", ols.summary())
        re = RandomEffects(yp, Xp).fit(**COV_PAINEL)
        log(f"\n----- Modelo {nome} - efeitos aleatórios -----\n", re.summary)
        stat, gl, p = hausman(PanelOLS(yp, Xp_fe, entity_effects=True, drop_absorbed=True).fit(),
                              RandomEffects(yp, Xp).fit())
        log(f"Hausman modelo {nome}: chi2({gl}) = {stat:.2f} | p = {p:.4f}")
        tabelas.append(pd.DataFrame({f"MQO_{nome}_coef": ols.params, f"MQO_{nome}_ep": ols.bse,
                                     f"MQO_{nome}_p": ols.pvalues}))
        tabelas.append(pd.DataFrame({f"EA_{nome}_coef": re.params, f"EA_{nome}_ep": re.std_errors,
                                     f"EA_{nome}_p": re.pvalues}))

# Persistência implícita (lambda) por grupo, modelo 1 com efeitos fixos
fe1 = PanelOLS(yp, sm.add_constant(dp[sem_pcap(MODELOS["1"])]), entity_effects=True,
               drop_absorbed=True).fit(**COV_PAINEL)
lam_priv = fe1.params["ROE_lag"]
lam_pub = lam_priv + fe1.params["PCap*ROE_lag"]
log(f"\nLambda (modelo 1, EF): privadas = {lam_priv:.4f} | públicas = {lam_pub:.4f}")

fa = PanelOLS(yp, sm.add_constant(dp[sem_pcap(MODELOS["assim"])]), entity_effects=True,
              drop_absorbed=True).fit(**COV_PAINEL)
log(f"Assimetria (EF): lambda com ROE_lag >= 0 = {fa.params['ROE_lag']:.4f} | "
    f"com ROE_lag < 0 = {fa.params['ROE_lag'] + fa.params['Neg*ROE_lag']:.4f} | "
    f"obs. com ROE_lag < 0: {int(dados['Neg'].sum()):,}")

pd.concat(tabelas, axis=1).round(6).to_csv(
    f"{RESULTADOS_DIR}/artigo3_coeficientes_{AMOSTRA}.csv", sep=";", decimal=",")
salvar_texto(f"artigo3_resultados_{AMOSTRA}.txt", "\n".join(saida))
