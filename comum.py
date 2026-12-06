"""Funções comuns aos scripts dos Artigos 2 e 3 da tese.

Lê a base analítica final do ETL, aplica o recorte de amostra, remove
faltantes e winsoriza as variáveis de instituição.
"""
import io
import os
import sys

import numpy as np
import pandas as pd

from config import BASE_FINAL, RESULTADOS_DIR

# Recorte da amostra:
#   "bancos" = só bancos (Tcb B1, B2 e B4), sem cooperativas e não bancárias
#              (amostra principal da tese)
#   "todas"  = todas as instituições da base (opcional, só para consulta)
AMOSTRA = os.environ.get("AMOSTRA", "bancos")
TCB_BANCOS = ["B1", "B2", "B4"]

ENTIDADE = "IdEntidade"   # identificador persistente da instituição (ETL)
TEMPO = "AnoMes"

CONTROLES = ["NRic", "Liq", "Tam", "Efic", "CTrib", "MF", "ALA", "DOTAT", "Pand"]
MACRO = ["TJur", "PIB"]

# Erros-padrão dos modelos de painel: agrupados por instituição e por
# trimestre (Cameron, Gelbach e Miller, 2011; Petersen, 2009). TJur e PIB são
# iguais para todos no trimestre, então os resíduos do mesmo trimestre também
# são correlacionados.
COV_PAINEL = dict(cov_type="clustered", cluster_entity=True, cluster_time=True)

# Só variáveis de instituição são winsorizadas. TJur e PIB são séries macro,
# iguais para todos no trimestre: cortar os extremos alteraria trimestres
# reais (por exemplo, a queda do PIB em 2020).
WINSOR = ["ROE", "ROE_lag", "NRic", "Liq", "Tam", "Efic", "CTrib", "MF", "ALA", "DOTAT"]


def carregar(colunas_obrigatorias, amostra=AMOSTRA):
    """Lê a gold, recorta a amostra e remove linhas com faltantes."""
    dados = pd.read_parquet(BASE_FINAL)
    if amostra == "bancos":
        dados = dados[dados["Tcb"].isin(TCB_BANCOS)]
    dados = dados.dropna(subset=[ENTIDADE, TEMPO] + list(colunas_obrigatorias)).copy()
    dados["PCap"] = dados["PCap"].astype(int)
    dados["Pand"] = dados["Pand"].astype(int)
    return dados


def grupos_mqo(dados):
    """Grupos para o agrupamento duplo no statsmodels (instituição e trimestre)."""
    return np.column_stack([dados[ENTIDADE].astype("category").cat.codes,
                            dados[TEMPO].astype("category").cat.codes])


def winsorizar(dados, colunas=WINSOR, p=0.01):
    """Corta cada coluna nos percentis p e 1-p da amostra."""
    for c in colunas:
        if c in dados.columns:
            lo, hi = dados[c].quantile([p, 1 - p])
            dados[c] = dados[c].clip(lo, hi)
    return dados


def painel(dados):
    """Índice (entidade, trimestre) exigido pelo linearmodels."""
    d = dados.copy()
    d[TEMPO] = pd.to_datetime(d[TEMPO].astype(str), format="%Y%m")
    return d.set_index([ENTIDADE, TEMPO]).sort_index()


def indice_trimestre(anomes):
    """AnoMes (200003, 200006, ...) -> contador sequencial de trimestres."""
    a = anomes // 100
    m = anomes % 100
    return a * 4 + (m - 1) // 3


def salvar_texto(nome, texto):
    os.makedirs(RESULTADOS_DIR, exist_ok=True)
    caminho = os.path.join(RESULTADOS_DIR, nome)
    with open(caminho, "w", encoding="utf-8") as f:
        f.write(texto)
    print(f"[salvo] {caminho}")


def hausman(fe, re):
    """Hausman FE x RE só com os coeficientes que variam no tempo.

    Retira a constante (no FE ela não tem o mesmo significado) e usa a
    pseudo-inversa, porque V_FE - V_RE nem sempre é positiva definida.
    """
    comuns = [c for c in fe.params.index if c in re.params.index and c != "const"]
    b = fe.params[comuns] - re.params[comuns]
    v = fe.cov.loc[comuns, comuns] - re.cov.loc[comuns, comuns]
    stat = float(b.T @ np.linalg.pinv(v.values) @ b)
    gl = len(comuns)
    from scipy.stats import chi2
    return stat, gl, 1 - chi2.cdf(stat, gl)


class Tee(io.StringIO):
    """Mostra na tela e guarda o texto (para salvar em resultados/)."""
    def write(self, s):
        sys.__stdout__.write(s)
        return super().write(s)
