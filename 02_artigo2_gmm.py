"""Artigo 2 da tese - robustez por System GMM, como pediram os pareceres.

Os pareceres de Determinantes e Persistência apontam que a endogeneidade não
foi tratada e sugerem o GMM sistêmico como teste de robustez. A equação (1)
ganha o ROE defasado (o GMM sistêmico é um estimador de painel dinâmico):

    ROE_it = a ROE_i,t-1 + b1 PCap + b2 TJur + b3 PIB + b4 PCap*TJur
             + b5 PCap*PIB + controles + e_it

Instrumentos (colapsados, defasagens 2 a 3):
- endógenas: ROE e os controles de balanço (NRic, Liq, Tam, Efic, CTrib, MF,
  ALA, DOTAT), instrumentados pelas próprias defasagens;
- exógenas: PCap, TJur, PIB, interações e Pand, como instrumentos de si mesmas.
Validação: Hansen (H0: instrumentos válidos) e AR(2) (H0: sem autocorrelação
de segunda ordem nos resíduos em diferença). Requer: pip install pydynpd
"""
import contextlib

import gmm_patch  # noqa: F401  (corrige o pydynpd para numpy >= 2)
from pydynpd import regression

from comum import (AMOSTRA, CONTROLES, ENTIDADE, MACRO, Tee, carregar,
                   indice_trimestre, salvar_texto, winsorizar)

ENDOGENAS = [c for c in CONTROLES if c != "Pand"]
EXOGENAS = ["PCap"] + MACRO + ["PCap_TJur", "PCap_PIB", "Pand"]

dados = winsorizar(carregar(["ROE", "PCap"] + MACRO + CONTROLES))
dados["PCap_TJur"] = dados["PCap"] * dados["TJur"]
dados["PCap_PIB"] = dados["PCap"] * dados["PIB"]
# Contador sequencial de trimestres, para L1 ser de fato t-1
dados["t"] = indice_trimestre(dados["AnoMes"].astype(int))
dados["id"] = dados[ENTIDADE].astype("category").cat.codes
dados = dados[["id", "t", "ROE"] + EXOGENAS + ENDOGENAS].copy()

comando = ("ROE L1.ROE " + " ".join(EXOGENAS + ENDOGENAS) +
           " | gmm(ROE, 2:3) gmm(" + " ".join(ENDOGENAS) + ", 2:3)"
           " iv(" + " ".join(EXOGENAS) + ") | collapse")

buf = Tee()
with contextlib.redirect_stdout(buf):
    print(f"Amostra: {AMOSTRA} | observações: {len(dados):,} | instituições: "
          f"{dados.id.nunique():,}")
    print(f"Comando pydynpd: {comando}\n")
    regression.abond(comando, dados, ["id", "t"])

salvar_texto(f"artigo2_gmm_{AMOSTRA}.txt", buf.getvalue())
