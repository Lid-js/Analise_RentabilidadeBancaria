"""Artigo 3 da tese - Mobilidade e convergência por cadeia de Markov.

Estados = quartis do ROE em cada trimestre (Baixo, Médio-Baixo, Médio-Alto,
Alto). Transição de t para t+1 só quando o trimestre seguinte é consecutivo
para a mesma instituição. Calcula a matriz de transição (geral, públicas,
privadas), a persistência por trimestre, a distribuição estacionária, o
teste qui-quadrado entre grupos, o tempo esperado no estado e a
probabilidade de chegar ao estado Alto em n trimestres.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402

from comum import (AMOSTRA, ENTIDADE, RESULTADOS_DIR, carregar,  # noqa: E402
                   indice_trimestre, salvar_texto, winsorizar)

ESTADOS = ["Baixo", "Medio-Baixo", "Medio-Alto", "Alto"]
GRUPOS = [(1, "Público"), (0, "Privado")]

saida = []
def log(*x):
    t = " ".join(str(i) for i in x)
    print(t)
    saida.append(t)


def matriz_transicao(t):
    return (pd.crosstab(t["estado"], t["estado_t1"], normalize="index")
            .reindex(index=ESTADOS, columns=ESTADOS, fill_value=0))


def estacionaria(m):
    P = m.values.T
    A = np.vstack([P - np.eye(len(ESTADOS)), np.ones(len(ESTADOS))])
    b = np.zeros(len(ESTADOS) + 1)
    b[-1] = 1
    pi = np.linalg.lstsq(A, b, rcond=None)[0]
    return pd.Series(pi, index=ESTADOS)


# 1. Dados e estados
dados = carregar(["ROE", "PCap"])
dados = winsorizar(dados, ["ROE"])
dados["estado"] = dados.groupby("AnoMes")["ROE"].transform(
    lambda x: pd.qcut(x, 4, labels=ESTADOS) if x.notna().sum() >= 4 else np.nan)
dados["t"] = indice_trimestre(dados["AnoMes"].astype(int))
dados = dados.sort_values([ENTIDADE, "t"])
g = dados.groupby(ENTIDADE)
dados["estado_t1"] = g["estado"].shift(-1)
consecutivo = g["t"].shift(-1) == dados["t"] + 1
trans = dados[consecutivo].dropna(subset=["estado", "estado_t1"])
log(f"Amostra: {AMOSTRA} | observações: {len(dados):,} | transições válidas "
    f"(trimestres consecutivos): {len(trans):,} | descartadas por lacuna: "
    f"{int((~consecutivo & g['t'].shift(-1).notna()).sum()):,}")

# 2. Matriz geral, persistência e estacionária
m = matriz_transicao(trans)
log("\nMatriz de transição - todas\n", m.round(4))
pers = []
for am, t in trans.groupby("AnoMes"):
    mm = matriz_transicao(t)
    pers.append(pd.Series(np.diag(mm.values), index=ESTADOS, name=am))
pers = pd.DataFrame(pers)
pers.round(4).to_csv(f"{RESULTADOS_DIR}/artigo3_markov_persistencia_trimestral_{AMOSTRA}.csv",
                     sep=";", decimal=",")
log("\nPersistência média por trimestre\n", pers.mean().round(4))
log("\nDistribuição estacionária - todas\n", estacionaria(m).round(4))

# 3. Públicas x privadas
matrizes = {}
for grupo, nome in GRUPOS:
    t = trans[trans.PCap == grupo]
    mg = matriz_transicao(t)
    matrizes[nome] = mg
    log(f"\nMatriz de transição - {nome} (n = {len(t):,})\n", mg.round(4))
    log(f"Distribuição estacionária - {nome}\n", estacionaria(mg).round(4))
    # Tempo esperado no estado (trimestres): 1 / (1 - p_ii), sem simulação
    log(f"Tempo esperado no estado (trimestres) - {nome}\n",
        pd.Series(1 / (1 - np.diag(mg.values)), index=ESTADOS).round(2))

# 3b. Número de transições por célula (base das probabilidades acima)
log("\nNúmero de transições por célula (linha = estado em t, coluna = t+1)")
contagens = {}
for grupo, nome in GRUPOS:
    t = trans[trans.PCap == grupo]
    cont = (pd.crosstab(t["estado"], t["estado_t1"])
            .reindex(index=ESTADOS, columns=ESTADOS, fill_value=0))
    contagens[nome] = cont
    log(f"\n{nome}\n", cont, f"\nmenor célula: {int(cont.values.min())}")
pd.concat(contagens, names=["Grupo", "estado"]).to_csv(
    f"{RESULTADOS_DIR}/artigo3_markov_contagens_{AMOSTRA}.csv", sep=";")

# 4. Qui-quadrado por estado de origem (H0: mesma distribuição de destino)
log("\nQui-quadrado públicas x privadas, por estado de origem")
for e in ESTADOS:
    tab = pd.DataFrame({nome: trans[(trans.PCap == grupo) & (trans.estado == e)]["estado_t1"]
                        .value_counts().reindex(ESTADOS, fill_value=0)
                        for grupo, nome in GRUPOS}).T
    c, p, gl, _ = chi2_contingency(tab)
    log(f"  {e:<12} chi2 = {c:8.2f} | gl = {gl} | p = {p:.4f}")

# 5. Probabilidade de estar no estado Alto após n trimestres: linha de P^n
n_max = 20
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, e in zip(axes.flatten(), ESTADOS):
    i = ESTADOS.index(e)
    for nome, cor in [("Público", "steelblue"), ("Privado", "tomato")]:
        P = matrizes[nome].values
        probs = [np.linalg.matrix_power(P, n)[i, 3] for n in range(1, n_max + 1)]
        ax.plot(range(1, n_max + 1), probs, color=cor, marker="o", ms=4, lw=2, label=nome)
    ax.axhline(0.25, color="gray", ls="--", lw=1, label="25%")
    ax.set_title(f"Partindo de: {e}")
    ax.set_xlabel("Trimestres")
    ax.set_ylabel("P(estado Alto)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{RESULTADOS_DIR}/artigo3_markov_prob_alto_{AMOSTRA}.png", dpi=150, bbox_inches="tight")
plt.close()

# 6. Mapas de calor
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (nome, mg) in zip(axes, matrizes.items()):
    sns.heatmap(mg, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, lw=0.5, ax=ax)
    ax.set_title(f"Matriz de transição - {nome}")
    ax.set_xlabel("Estado t+1")
    ax.set_ylabel("Estado t")
plt.tight_layout()
plt.savefig(f"{RESULTADOS_DIR}/artigo3_markov_heatmap_{AMOSTRA}.png", dpi=150, bbox_inches="tight")
plt.close()

# 7. Robustez ao número de estados: tercis (k = 3) e quintis (k = 5).
# Os estados extremos são sempre o primeiro (Baixo) e o último (Alto).
log("\nRobustez ao número de estados (k)")
linhas_k = []
for k in (3, 4, 5):
    rot = list(range(k))
    d = dados.copy()
    d["e"] = d.groupby("AnoMes")["ROE"].transform(
        lambda x: pd.qcut(x, k, labels=rot) if x.notna().sum() >= k else np.nan)
    d["e1"] = d.groupby(ENTIDADE)["e"].shift(-1)
    tk = d[consecutivo].dropna(subset=["e", "e1"])
    for grupo, nome in GRUPOS:
        t = tk[tk.PCap == grupo]
        cont = pd.crosstab(t["e"], t["e1"]).reindex(index=rot, columns=rot, fill_value=0)
        P = cont.div(cont.sum(axis=1), axis=0)
        A = np.vstack([P.values.T - np.eye(k), np.ones(k)])
        b = np.zeros(k + 1); b[-1] = 1
        pi = np.linalg.lstsq(A, b, rcond=None)[0]
        linhas_k.append({"k": k, "grupo": nome, "transicoes": len(t),
                         "menor_celula": int(cont.values.min()),
                         "perm_baixo": P.values[0, 0], "perm_alto": P.values[-1, -1],
                         "pi_baixo": pi[0], "pi_alto": pi[-1],
                         "pi_metade_superior": pi[k - k // 2:].sum()})
    for e in rot:
        tab = pd.DataFrame({nome: tk[(tk.PCap == grupo) & (tk.e == e)]["e1"]
                            .value_counts().reindex(rot, fill_value=0)
                            for grupo, nome in GRUPOS}).T
        c, pv, gl, _ = chi2_contingency(tab)
        log(f"  k = {k} | estado {e + 1} de {k}: chi2 = {c:7.2f} | gl = {gl} | p = {pv:.4f}")
rk = pd.DataFrame(linhas_k)
rk.round(4).to_csv(f"{RESULTADOS_DIR}/artigo3_markov_robustez_k_{AMOSTRA}.csv",
                   sep=";", decimal=",", index=False)
log("\n", rk.round(4).to_string(index=False))
log("(pi_metade_superior: k = 3 soma só o tercil alto; k = 4, os dois quartis "
    "superiores; k = 5, os dois quintis superiores)")

salvar_texto(f"artigo3_markov_{AMOSTRA}.txt", "\n".join(saida))
