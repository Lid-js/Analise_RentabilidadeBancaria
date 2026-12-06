"""Artigo 3 da tese - Robustez por System GMM (Arellano-Bover/Blundell-Bond).

1) Modelo 1 completo, mesma especificação da Tabela 3, para a coluna de GMM:

    ROE_it = l ROE_i,t-1 + d PCap*ROE_i,t-1 + PCap + TJur + PIB + controles + e_it

   Instrumentos (colapsados, defasagens 2 a 3), como no Artigo 2:
   - endógenas: ROE, PCap*ROE e os controles de balanço (NRic, Liq, Tam, Efic,
     CTrib, MF, ALA, DOTAT), instrumentados pelas próprias defasagens;
   - exógenas: PCap, TJur, PIB e Pand, como instrumentos de si mesmas.

2) Persistência por grupo (ROE_it = l ROE_i,t-1 + controles), para a amostra
   completa e separadamente para privadas e públicas, com o ROE instrumentado
   pelas defasagens 2 a 3 e os controles como exógenos.

Validação: Hansen (H0: instrumentos válidos) e AR(2). Requer: pip install pydynpd
"""
import contextlib

import gmm_patch  # noqa: F401  (corrige o pydynpd para numpy >= 2)
from pydynpd import regression

from comum import (AMOSTRA, CONTROLES, ENTIDADE, MACRO, Tee, carregar,
                   indice_trimestre, salvar_texto, winsorizar)

controles = MACRO + CONTROLES
ENDOGENAS = [c for c in CONTROLES if c != "Pand"]
EXOGENAS = ["PCap"] + MACRO + ["Pand"]

dados = winsorizar(carregar(["ROE", "PCap"] + controles))
dados["PCap_ROE"] = dados["PCap"] * dados["ROE"]
# O pydynpd defasa pelo valor do tempo: AnoMes pula de 200003 para 200006,
# então é preciso um contador sequencial de trimestres para L1 ser t-1.
dados["t"] = indice_trimestre(dados["AnoMes"].astype(int))
dados["id"] = dados[ENTIDADE].astype("category").cat.codes
dados = dados[["id", "t", "ROE", "PCap_ROE", "PCap"] + controles].copy()

modelo1 = ("ROE L1.ROE L1.PCap_ROE " + " ".join(EXOGENAS + ENDOGENAS) +
           " | gmm(ROE, 2:3) gmm(PCap_ROE, 2:3) gmm(" + " ".join(ENDOGENAS) + ", 2:3)"
           " iv(" + " ".join(EXOGENAS) + ") | collapse")
por_grupo = ("ROE L1.ROE " + " ".join(controles) +
             " | gmm(ROE, 2:3) iv(" + " ".join(controles) + ") | collapse")

buf = Tee()
with contextlib.redirect_stdout(buf):
    print(f"Amostra: {AMOSTRA} | observações: {len(dados):,} | instituições: {dados.id.nunique():,}")
    print(f"\n>>> System GMM - Modelo 1 completo (coluna da Tabela 3)\nComando: {modelo1}")
    regression.abond(modelo1, dados.copy(), ["id", "t"])
    for nome, d in [("amostra completa", dados),
                    ("privadas", dados[dados.PCap == 0]),
                    ("públicas", dados[dados.PCap == 1])]:
        print(f"\n>>> System GMM por grupo - {nome}")
        regression.abond(por_grupo, d.drop(columns=["PCap", "PCap_ROE"]).copy(), ["id", "t"])

salvar_texto(f"artigo3_gmm_{AMOSTRA}.txt", buf.getvalue())
