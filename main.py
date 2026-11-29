"""Punto de entrada único del proyecto (regla 6 de la pauta).

Corre de punta a punta:
  1. Verifica/descarga el extracto local de datos (data/raw).
  2. Ejecuta el notebook de análisis (versión local de FINANZAS_FINAL) y el de figuras y tablas.
  3. Indica cómo abrir el dashboard.

Uso:  uv run python main.py
"""
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

from extraer_datos import extraer  # noqa: E402

NOTEBOOKS = [
    RAIZ / "notebooks" / "analisis.ipynb",
    RAIZ / "notebooks" / "figuras.ipynb",
]


def correr_notebook(ruta: Path) -> None:
    print(f"\n>> Ejecutando {ruta.name} ...")
    subprocess.run(
        [
            sys.executable, "-m", "jupyter", "nbconvert",
            "--to", "notebook", "--execute", "--inplace",
            "--ExecutePreprocessor.timeout=-1",
            str(ruta),
        ],
        check=True,
        cwd=ruta.parent,
    )


def main() -> None:
    print("== 1. Datos ==")
    extraer()

    print("\n== 2. Análisis ==")
    for nb in NOTEBOOKS:
        if not nb.exists():
            sys.exit(f"Falta {nb.relative_to(RAIZ)}. Copia la versión final al repositorio.")
        correr_notebook(nb)

    print("\n== 3. Dashboard ==")
    print("Listo. Resultados en data/resultados, figuras en data/figuras y tablas en data/tablas.")
    print("Para abrir el dashboard:  uv run streamlit run app.py")


if __name__ == "__main__":
    main()
