"""Artigo 3 da tese - Robustez por System GMM (Arellano-Bover/Blundell-Bond).

ROE_it = b0 + lambda ROE_i,t-1 + controles + e_it, estimado para a amostra
completa e separadamente para privadas e públicas, com pydynpd.
Instrumentos: defasagens 2 a 3 do ROE, colapsados para não multiplicar o
número de instrumentos (T passa de 100 trimestres).

Requer: pip install pydynpd
"""
import contextlib

import gmm_patch  # noqa: F401  (corrige o pydynpd para numpy >= 2)
from pydynpd import regression

from comum import (AMOSTRA, CONTROLES, ENTIDADE, MACRO, Tee, carregar,
                   indice_trimestre, salvar_texto, winsorizar)


# ---- Dados ----
controles = MACRO + CONTROLES
dados = winsorizar(carregar(["ROE", "PCap"] + controles))
# O pydynpd defasa pelo valor do tempo: AnoMes pula de 200003 para 200006,
# então é preciso um contador sequencial de trimestres para L1 ser t-1.
dados["t"] = indice_trimestre(dados["AnoMes"].astype(int))
dados["id"] = dados[ENTIDADE].astype("category").cat.codes
dados = dados[["id", "t", "ROE", "PCap"] + controles]
comando = ("ROE L1.ROE " + " ".join(controles) +
           " | gmm(ROE, 2:3) iv(" + " ".join(controles) + ") | collapse")

buf = Tee()
with contextlib.redirect_stdout(buf):
    print(f"Amostra: {AMOSTRA} | observações: {len(dados):,} | instituições: {dados.id.nunique():,}")
    for nome, d in [("amostra completa", dados),
                    ("privadas", dados[dados.PCap == 0]),
                    ("públicas", dados[dados.PCap == 1])]:
        print(f"\n>>> System GMM - {nome}")
        regression.abond(comando, d.drop(columns="PCap").copy(), ["id", "t"])

salvar_texto(f"artigo3_gmm_{AMOSTRA}.txt", buf.getvalue())
