"""Artigo 2 da tese - Determinantes da rentabilidade bancária.

Equação (1):
    ROE_it = b0 + b1 PCap_it + b2 TJur_t + b3 PIB_t
             + b4 PCap_it*TJur_t + b5 PCap_it*PIB_t + controles + e_it

Estimador principal: efeitos fixos de instituição. Como o efeito fixo absorve
o PCap (quase nenhuma instituição muda de controle), b1 (H3) é lido no MQO
agrupado, nos efeitos aleatórios e no estimador between; b4 e b5 seguem no
efeito fixo. Erros-padrão agrupados por instituição e por trimestre.
"""
import pandas as pd
import statsmodels.api as sm
from linearmodels.panel import BetweenOLS, PanelOLS, RandomEffects
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor

from comum import (AMOSTRA, CONTROLES, COV_PAINEL, ENTIDADE, MACRO, RESULTADOS_DIR,
                   carregar, grupos_mqo, hausman, painel, salvar_texto, winsorizar)

VARS = ["ROE", "PCap"] + MACRO + CONTROLES
REGRESSORES = ["PCap", "TJur", "PIB", "PCap*TJur", "PCap*PIB"] + CONTROLES

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


# 1. Dados
dados = carregar(VARS)
log(f"Amostra: {AMOSTRA} | observações: {len(dados):,} | "
    f"instituições: {dados[ENTIDADE].nunique():,} | públicas: "
    f"{dados.loc[dados.PCap == 1, ENTIDADE].nunique()}")
log("\nDescritiva antes da winsorização\n", dados[VARS].describe().round(4).T)

dados = winsorizar(dados)
log("\nDescritiva após winsorização (tabela do artigo)\n", dados[VARS].describe().round(4).T)
log("\nCorrelação de Pearson (atenção a |r| > 0,7)\n", dados[VARS].corr().round(2))

# 2. Teste t do ROE: públicas x privadas
t, p = stats.ttest_ind(dados.loc[dados.PCap == 0, "ROE"], dados.loc[dados.PCap == 1, "ROE"],
                       equal_var=False)
log(f"\nTeste t (Welch) ROE privadas x públicas: t = {t:.4f} | p = {p:.4f}")

# 3. Interações
dados["PCap*TJur"] = dados["PCap"] * dados["TJur"]
dados["PCap*PIB"] = dados["PCap"] * dados["PIB"]

# 4. MQO agrupado (comparação) e diagnósticos
X = sm.add_constant(dados[REGRESSORES])
y = dados["ROE"]
ols = sm.OLS(y, X).fit()
ols_hc1 = sm.OLS(y, X).fit(cov_type="HC1")
ols_cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": grupos_mqo(dados)})
log("\nMQO agrupado - erros agrupados por instituição e trimestre\n", ols_cl.summary())

vif = pd.DataFrame({"Variável": X.columns,
                    "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]})
log("\nVIF (interações com PCap têm VIF alto por construção)\n", vif.round(2))

reset = linear_reset(ols, power=2, use_f=True)
log(f"\nRESET (H0: sem variáveis omitidas): F = {reset.fvalue:.4f} | p = {reset.pvalue:.4f}")
jb, jb_p, assim, curt = sm.stats.jarque_bera(ols.resid)
log(f"Jarque-Bera (H0: normalidade): JB = {jb:.2f} | p = {jb_p:.4f} | "
    f"assimetria = {assim:.2f} | curtose = {curt:.2f}")
bp = het_breuschpagan(ols.resid, ols.model.exog)
log(f"Breusch-Pagan (H0: homocedasticidade): LM = {bp[0]:.2f} | p = {bp[1]:.4f}")

# 5. Painel
# Com efeitos fixos, b1 (PCap) só é identificado pelas instituições que
# mudaram de controle no período; o efeito fixo absorve o resto.
troca = dados.groupby(ENTIDADE)["PCap"].nunique()
log(f"\nInstituições que mudaram de PCap na amostra: {(troca > 1).sum()} "
    f"(são só elas que identificam b1 no modelo de efeitos fixos)")

dp = painel(dados)
yp = dp["ROE"]
Xp = sm.add_constant(dp[REGRESSORES])

# PCap quase não varia dentro do banco (poucas trocas de controle), então o
# efeito fixo o absorve: o EF é estimado sem PCap. O efeito de nível da
# propriedade (H3) é lido no MQO, no EA, no between e no GMM; as interações
# com PCap seguem identificadas no EF.
Xp_fe = sm.add_constant(dp[[r for r in REGRESSORES if r != "PCap"]])
fe = PanelOLS(yp, Xp_fe, entity_effects=True, drop_absorbed=True).fit(**COV_PAINEL)
log("\nEfeitos fixos (sem PCap) - erros agrupados por instituição e trimestre\n",
    fe.summary)

re = RandomEffects(yp, Xp).fit(**COV_PAINEL)
log("\nEfeitos aleatórios - erros agrupados por instituição e trimestre\n", re.summary)

# Between: uma linha por instituição (médias do período). Compara públicas e
# privadas entre si; é onde PCap (H3) é identificado sem depender de troca
# de controle. Erros robustos (uma observação por instituição).
be = BetweenOLS(yp, Xp).fit(cov_type="robust")
log("\nEstimador between - médias por instituição, erros robustos\n", be.summary)

# Hausman com as matrizes convencionais (sem correção robusta)
fe_h = PanelOLS(yp, Xp_fe, entity_effects=True, drop_absorbed=True).fit()
re_h = RandomEffects(yp, Xp).fit()
stat, gl, p = hausman(fe_h, re_h)
log(f"\nHausman (H0: efeitos aleatórios consistentes): chi2({gl}) = {stat:.2f} | p = {p:.4f}")

# 6. Tabela comparativa
def col(m, nome):
    se = m.std_errors if hasattr(m, "std_errors") else m.bse
    pv = m.pvalues
    return pd.DataFrame({f"{nome}_coef": m.params, f"{nome}_ep": se, f"{nome}_p": pv})

tab = pd.concat([col(ols_hc1, "MQO_HC1"), col(ols_cl, "MQO_cluster2"),
                 col(fe, "EF_cluster2"), col(re, "EA_cluster2"), col(be, "Between")], axis=1)
tab.round(6).to_csv(f"{RESULTADOS_DIR}/artigo2_coeficientes_{AMOSTRA}.csv",
                    sep=";", decimal=",")
salvar_texto(f"artigo2_resultados_{AMOSTRA}.txt", "\n".join(saida))
