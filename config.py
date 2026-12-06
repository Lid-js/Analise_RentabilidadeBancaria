import os

REPOS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_DIR = os.path.join(REPOS_DIR, "ETL_RentabilidadeBancaria", "dados", "ifdata_output", "gold")
BASE_FINAL = os.environ.get("BASE_FINAL", os.path.join(GOLD_DIR, "base_analitica_final.parquet"))
RESULTADOS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
