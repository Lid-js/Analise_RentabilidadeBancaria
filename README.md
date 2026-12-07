# Análise – Rentabilidade Bancária

Análises econométricas da tese, a partir da base gold do repositório
`ETL_RentabilidadeBancaria` (lida direto do caminho dele; ver `config.py`).
Mesma estrutura do ETL: etapas numeradas, um orquestrador e um projeto do
Visual Studio (`Analise_RentabilidadeBancaria.slnx`).

## Etapas

| Arquivo | Artigo da tese | O que faz |
|---|---|---|
| `01_artigo2_determinantes.py` | Artigo 2 | MQO, efeitos fixos, aleatórios, between, Hausman e diagnósticos |
| `02_artigo2_gmm.py` | Artigo 2 | robustez por GMM sistêmico (pedido nos pareceres) |
| `03_artigo3_persistencia.py` | Artigo 3 | modelos 1, 2 e 2b, robustez sem controles, Hausman |
| `04_artigo3_gmm.py` | Artigo 3 | robustez por GMM sistêmico |
| `05_artigo3_markov.py` | Artigo 3 | cadeia de Markov, transições por célula e robustez com tercis e quintis |
| `06_diagnosticos.py` | Artigos 2 e 3 | frequências das dummies, correlações com significância, Mundlak e RESET |
| `07_segmentos.py` | Artigos 2 e 3 | robustez por segmento prudencial (S1 a S5), estimado pelos limites da Res. 4.553 |
| `08_robustez_inflacao.py` | Artigos 2 e 3 | robustez com o IPCA de 12 meses como controle adicional e VIFs |
| `09_robustez_roa.py` | Artigo 3 | robustez com o ROA (lucro anualizado / ativo do trimestre anterior) como métrica de persistência |

Apoio: `config.py` (caminhos), `comum.py` (leitura, amostra, winsorização,
erros-padrão, Hausman), `gmm_patch.py` (correção do pydynpd para numpy 2).
As saídas (txt, csv, png) vão para `resultados/`. A numeração dos artigos
segue a tese (o Artigo 1 é o pipeline do ETL).

## Como rodar

```
pip install -r requirements.txt
python Analise_RentabilidadeBancaria.py                   # tudo, nas duas amostras
python Analise_RentabilidadeBancaria.py 01 03             # só as etapas 01 e 03
python Analise_RentabilidadeBancaria.py --amostra bancos  # só a amostra da tese
```

## Amostras

- `bancos` (amostra da tese): só bancos, Tcb B1, B2 e B4. Cooperativas não
  maximizam lucro para acionista, têm regulação própria e são 71% das
  observações; não bancárias (N1, N2, N4) não fazem intermediação bancária.
- `todas` (consulta): todas as instituições da base. Não entra na tese.

Por padrão o orquestrador roda as duas.

Os arquivos em `resultados/` levam o sufixo da amostra. Cada etapa também roda
sozinha (`python 01_artigo2_determinantes.py`, amostra principal). As etapas
de GMM levam alguns minutos na amostra completa.

## Decisões de método

- Leitura direta do parquet da gold do ETL.
- Instituição identificada por `IdEntidade` (não muda quando o código troca),
  e não por `CodInst`.
- Winsorização a 1% só nas variáveis de instituição; TJur e PIB não são
  cortados, porque são séries macro iguais para todos no trimestre.
- Erros-padrão agrupados por instituição e por trimestre (agrupamento duplo,
  `COV_PAINEL` em `comum.py`) no MQO, nos efeitos fixos e nos aleatórios.
  Erros só robustos à heterocedasticidade subestimariam os de TJur e PIB.
- Artigo 2: estimador between (médias por instituição) para o PCap (H3), que
  o efeito fixo absorve; GMM sistêmico como robustez.
- Hausman sem a constante e com pseudo-inversa.
- Teste t de Welch (variâncias diferentes entre públicas e privadas) e
  Jarque-Bera para a normalidade dos resíduos.
- Artigo 3, modelo 2: além da equação da tese, roda a variante `2b` com
  `PCap*TJur` e `PCap*PIB`, termos de ordem inferior que faltam para a
  interação tripla.
- GMM: contador sequencial de trimestres (com `AnoMes`, `L1` não acha t-1) e
  instrumentos colapsados.
- Markov: transição só entre trimestres consecutivos da mesma instituição;
  tempo esperado no estado por 1/(1-p_ii) e probabilidade de chegar ao estado
  Alto por P^n.
