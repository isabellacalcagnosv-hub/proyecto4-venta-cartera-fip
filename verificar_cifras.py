"""Revisa que, con los supuestos base, las cifras del dashboard calcen con las del notebook final.
Uso:  python verificar_cifras.py"""
from pathlib import Path
import numpy as np, pandas as pd

RES = Path(__file__).parent / "data" / "resultados"
cand = pd.read_parquet(RES / "candidatas.parquet")
D = np.load(RES / "simulaciones.npz", allow_pickle=True)["dias_pago"][:, 1000:].astype(float)
sup = pd.read_csv(RES / "supuestos_base.csv", index_col=0).iloc[:, 0]
R, K = sup["tasa_fondo"], sup["costo_fondo_propio"]
m, p1 = cand["monto"].to_numpy() / 1e6, cand["plazo_pactado"].to_numpy() - 1.0
riesgo = pd.read_csv(RES / "riesgo_estrategias.csv", index_col=0)
fondos = pd.read_csv(RES / "ganancia_por_fondo.csv").set_index("fondo")
val = pd.read_csv(RES / "valoracion_por_venta.csv")
wf = pd.read_csv(RES / "walk_forward.csv")
bien = True


def chequea(nombre, obtenido, esperado, tol):
    global bien
    ok = np.isclose(obtenido, esperado, atol=tol)
    bien &= bool(ok)
    print(f"{'OK ' if ok else 'NO '} {nombre:48s} dashboard {obtenido:9.3f} | esperado {esperado:9.3f}")


pools = {"Vender todo": (np.ones(len(cand), bool), 30.8, 24.0, 38.1, None, None),
         "Lo que vendió el factoring": (cand["vendido"].to_numpy(bool), 29.5, 22.6, 36.6, None, None),
         "Pool óptimo": (cand["en_pool_optimo"].to_numpy(bool), 29.8, 24.6, 35.7, 1414, 6887),
         "Pool neutral": (cand["en_pool_neutral"].to_numpy(bool), 26.9, 21.1, 33.2, 1444, 7345)}
for nombre, (mask, g, lo, hi, nf, mt) in pools.items():
    w = m * mask
    gan = (K * (w @ D) - R * (w * p1).sum()) / 30
    chequea(f"Ganancia {nombre}", np.median(gan), g, 0.05)
    chequea(f"  P10 {nombre}", np.percentile(gan, 10), lo, 0.05)
    chequea(f"  P90 {nombre}", np.percentile(gan, 90), hi, 0.05)
    if nf:
        chequea(f"  Facturas {nombre}", mask.sum(), nf, 0.5)
        chequea(f"  Monto (MM$) {nombre}", w.sum(), mt, 0.5)

es = riesgo.columns[1]
chequea("ES 97,5 % factoring", riesgo.loc["Lo que vendió el factoring", es], 254.5, 0.05)
chequea("ES 97,5 % pool neutral", riesgo.loc["Óptimo neutral", es], 218.0, 0.05)
if (RES / "reduccion_riesgo.csv").exists():
    dif = pd.read_csv(RES / "reduccion_riesgo.csv")["reduccion_ES_MM"].iloc[0]
else:
    dif = riesgo.loc["Óptimo neutral", es] - riesgo.loc["Lo que vendió el factoring", es]
chequea("Reducción de riesgo (MM$)", dif, -36.7, 0.05)
chequea("Reducción de riesgo (%)", 100 * dif / riesgo.loc["Lo que vendió el factoring", es], -14, 0.5)

tm = pd.read_csv(RES / "tasa_maxima.csv").sort_values("k")
t10, t50, t90 = (100 * float(np.interp(K, tm["k"], tm[c])) for c in ["tasa_max_P10", "tasa_max_mediana", "tasa_max_P90"])
chequea("Tasa máxima del fondo, mediana (%)", t50, 1.45, 0.005)
chequea("  P10 (%)", t10, 1.38, 0.005)
chequea("  P90 (%)", t90, 1.51, 0.005)
print(f"    (costo propio bajo el cual vender deja de convenir: "
      f"{100 * float(np.interp(0, tm['ganancia_mediana_MM'], tm['k'])):.2f} %)")

chequea("Fondo 4: ganancia mediana (MM$)", fondos.loc[4, "ganancia_mediana_MM"], -2.18, 0.005)
chequea("Fondo 4: costo de equilibrio (%)", 100 * fondos.loc[4, "k_equilibrio"], 1.65, 0.005)
chequea("Ventas con el valor realizado dentro de P10–P90 (%)", 100 * val["realizado_dentro_P10_P90"].mean(), 80, 0.5)
chequea("C-index promedio Cox", wf["C_Cox"].mean(), 0.674, 0.0005)
chequea("C-index promedio Kaplan-Meier", wf["C_KM"].mean(), 0.669, 0.0005)
print("\nTODO CALZA" if bien else "\nHAY CIFRAS QUE NO CALZAN: revisar las marcadas con NO")
