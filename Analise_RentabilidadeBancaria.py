# -*- coding: utf-8 -*-
"""
Analise_RentabilidadeBancaria.py
Orquestrador das análises da tese, a partir da base gold do ETL.

Roda as etapas em sequência:
    01_artigo2_determinantes.py -> Artigo 2: MQO, efeitos fixos, aleatórios e between
    02_artigo2_gmm.py           -> Artigo 2: robustez por GMM sistêmico
    03_artigo3_persistencia.py  -> Artigo 3: modelos 1 e 2 e robustez sem controles
    04_artigo3_gmm.py           -> Artigo 3: robustez por GMM sistêmico
    05_artigo3_markov.py        -> Artigo 3: cadeia de Markov

Amostra da tese: "bancos" (B1, B2 e B4), o padrão. Opcionalmente, "todas"
roda com todas as instituições da base (com cooperativas e não bancárias),
apenas para consulta; não entra na tese. Saídas em resultados/, com o sufixo
da amostra no nome do arquivo. Exemplos:
    python Analise_RentabilidadeBancaria.py                   (tudo, amostra de bancos)
    python Analise_RentabilidadeBancaria.py 01 03             (só as etapas 01 e 03)
    python Analise_RentabilidadeBancaria.py --amostra todas   (base completa, opcional)
"""

import argparse
import os
import subprocess
import sys

PASTA = os.path.dirname(os.path.abspath(__file__))

ETAPAS = [
    "01_artigo2_determinantes.py",
    "02_artigo2_gmm.py",
    "03_artigo3_persistencia.py",
    "04_artigo3_gmm.py",
    "05_artigo3_markov.py",
]


def main():
    parser = argparse.ArgumentParser(description="Análises da tese de rentabilidade bancária")
    parser.add_argument("etapas", nargs="*", help="prefixos das etapas (ex.: 01 03); vazio = todas")
    parser.add_argument("--amostra", choices=["bancos", "todas", "ambas"], default="bancos",
                        help="recorte da amostra (padrão: bancos)")
    args = parser.parse_args()

    amostras = ["bancos", "todas"] if args.amostra == "ambas" else [args.amostra]

    for amostra in amostras:
        env = dict(os.environ, AMOSTRA=amostra)  # lido por comum.py
        for etapa in ETAPAS:
            if args.etapas and not any(etapa.startswith(p) for p in args.etapas):
                continue
            print(f"\n>>> Executando {etapa} | amostra: {amostra}\n", flush=True)
            subprocess.run([sys.executable, os.path.join(PASTA, etapa)],
                           cwd=PASTA, env=env, check=True)


if __name__ == "__main__":
    main()
