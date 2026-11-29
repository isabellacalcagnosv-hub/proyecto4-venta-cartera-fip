"""Descarga el extracto local de la base (una sola vez) a data/raw/*.parquet.

Solo se conecta a MySQL si falta alguna tabla. Las credenciales se leen desde .env.
"""
import os
from pathlib import Path

import pandas as pd

TABLAS = [
    "operacion", "operacionDocumento", "operacionDocumento_v2", "cliente", "deudor",
    "cancelacion", "cancelacionFIP", "abonoFIP", "ventaCarteraFip", "prorroga",
    "cob_cartera", "cob_mora", "cob_provision", "cob_tipoGestion",
    "operacionDocumentoEstado", "producto", "rubro", "region", "comuna",
]

RAIZ = Path(__file__).resolve().parents[1]
DATA_RAW = RAIZ / "data" / "raw"


def tablas_faltantes() -> list[str]:
    return [t for t in TABLAS if not (DATA_RAW / f"{t}.parquet").exists()]


def extraer(forzar: bool = False) -> None:
    faltantes = TABLAS if forzar else tablas_faltantes()
    if not faltantes:
        print(f"Extracto local completo en {DATA_RAW} ({len(TABLAS)} tablas).")
        return

    from dotenv import load_dotenv
    from sqlalchemy import URL, create_engine

    load_dotenv(RAIZ / ".env")
    url = URL.create(
        drivername="mysql+pymysql",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASS"],
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
    )
    engine = create_engine(url)
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    for t in faltantes:
        print(f"Descargando {t}...")
        pd.read_sql(f"SELECT * FROM `{t}`", engine).to_parquet(DATA_RAW / f"{t}.parquet")
    print("Extracto listo.")


if __name__ == "__main__":
    extraer()
