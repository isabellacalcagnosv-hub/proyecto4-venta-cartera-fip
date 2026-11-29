"""Dashboard: venta de cartera de factoring a fondos de inversión (FIP).

Se abre con:  streamlit run app.py
Usa solo los archivos de data/resultados (sin internet ni base de datos).
Montos en millones de pesos (MM$) y tasas en % mensual.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

# ----------------------------------------------------------------------------
# Configuración general
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Venta de cartera a fondos", page_icon="📈", layout="wide")

RES = Path(__file__).parent / "data" / "resultados"

ROSADO, AZUL, AMBAR = "#D6336C", "#1E78D8", "#C27C0E"
GRIS, TINTA, TINTA_SUAVE = "#B9BEC6", "#1F2328", "#5B636E"

ESC_EVAL = 1000        # escenarios 1.000–1.999: los que usó el notebook para evaluar los pools
N_SIM_ES = 8000        # escenarios de la simulación de riesgo de la sección 2
TOL_LIMITE = 0.0005    # 0,05 puntos: diferencia mínima para decir que un fondo "conviene"

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem;}
      [data-testid="stMetricLabel"] p {color: #5B636E; font-size: 0.9rem;}
      h1, h2, h3 {color: #1F2328;}
    </style>
    """,
    unsafe_allow_html=True,
)


def num(x, d=1):
    """Número con formato chileno: miles con punto, decimales con coma."""
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=2):
    return num(x, d) + " %"


def estilo(fig, titulo, xt=None, yt=None, alto=420):
    """Estilo común de los gráficos (colores del informe)."""
    fig.update_layout(
        title=dict(text=titulo, x=0, xanchor="left", font=dict(size=16, color=TINTA)),
        font=dict(color=TINTA_SUAVE, size=12),
        plot_bgcolor="white", paper_bgcolor="white",
        height=alto, margin=dict(l=10, r=10, t=60, b=40),
        separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=-0.35, x=0),
    )
    fig.update_xaxes(title=xt, showgrid=False, linecolor=GRIS, zeroline=False)
    fig.update_yaxes(title=yt, gridcolor="#ECEEF1", linecolor=GRIS, zeroline=False)
    return fig


# ----------------------------------------------------------------------------
# Carga de datos (una sola vez)
# ----------------------------------------------------------------------------
ARCHIVOS = ["candidatas.parquet", "simulaciones.npz", "ganancia_por_fondo.csv",
            "valoracion_por_venta.csv", "frontera_pool.csv", "pool_neutral.csv",
            "riesgo_estrategias.csv", "sensibilidad.csv", "ventas_por_fondo.csv",
            "ventas_por_mes.csv", "walk_forward.csv", "supuestos_base.csv"]

faltan = [a for a in ARCHIVOS if not (RES / a).exists()]
if faltan:
    st.error("Faltan archivos en data/resultados: " + ", ".join(faltan))
    st.stop()


@st.cache_data
def cargar():
    cand = pd.read_parquet(RES / "candidatas.parquet").reset_index(drop=True)
    for c in ["vendido", "en_pool_optimo", "en_pool_neutral"]:
        cand[c] = cand[c].astype(bool)
    cand["monto"] = pd.to_numeric(cand["monto"], errors="coerce")
    cand["deudorRubro"] = cand["deudorRubro"].fillna("Sin rubro")
    z = np.load(RES / "simulaciones.npz", allow_pickle=True)
    sup = pd.read_csv(RES / "supuestos_base.csv", index_col=0).iloc[:, 0]
    return dict(
        cand=cand,
        dias=z["dias_pago"][:, ESC_EVAL:].astype(np.float64),   # días de pago (facturas × escenarios)
        cod_rubro=z["cod_rubro"], rubros=z["rubros"], impago=z["impago_real"],
        fondos=pd.read_csv(RES / "ganancia_por_fondo.csv"),
        val=pd.read_csv(RES / "valoracion_por_venta.csv"),
        frontera=pd.read_csv(RES / "frontera_pool.csv"),
        neutral=pd.read_csv(RES / "pool_neutral.csv"),
        riesgo=pd.read_csv(RES / "riesgo_estrategias.csv", index_col=0),
        sens=pd.read_csv(RES / "sensibilidad.csv"),
        vfondo=pd.read_csv(RES / "ventas_por_fondo.csv"),
        vmes=pd.read_csv(RES / "ventas_por_mes.csv"),
        wf=pd.read_csv(RES / "walk_forward.csv"),
        sup=sup,
    )


D = cargar()
cand, dias, sup = D["cand"], D["dias"], D["sup"]
if len(cand) != dias.shape[0]:
    st.error("candidatas.parquet y simulaciones.npz no tienen el mismo número de facturas.")
    st.stop()

monto_mm = cand["monto"].to_numpy() / 1e6               # monto de cada factura (MM$)
p1 = cand["plazo_pactado"].to_numpy() - 1.0             # días que cobra el fondo (venta al día siguiente)
n_fact = len(cand)

# ----------------------------------------------------------------------------
# Cálculos
# ----------------------------------------------------------------------------


def ganancia_pool(w, r, k):
    """Ganancia de vender frente a retener, en cada escenario (MM$).

    ganancia = monto·(1 − r·(plazo−1)/30) − monto·(1 − k·dias_pago/30), sumada sobre el pool.
    Devuelve (precio que paga el fondo, valor de retener por escenario, ganancia por escenario).
    """
    total = w.sum()
    q = (w * p1).sum()
    sd = w @ dias
    precio = total - r * q / 30
    retener = total - k * sd / 30
    return precio, retener, precio - retener


def rango(x):
    return np.percentile(x, 10), np.median(x), np.percentile(x, 90)


def es_a(x, a=0.975):
    q = np.quantile(x, a)
    return x[x >= q].mean()


@st.cache_data(show_spinner="Simulando el riesgo de recompra…")
def indicadores(rho, cod_rubro, n_rub, a, b, S=N_SIM_ES, seed=7):
    """1 si la factura no paga en el escenario (factor común + factor del rubro + riesgo propio)."""
    rg = np.random.default_rng(seed)
    n = len(cod_rubro)
    umbral = norm.ppf(rg.beta(a, b, S))
    Z = rg.standard_normal(S)
    Zr = rg.standard_normal((n_rub, S))
    out = np.empty((n, S), dtype=np.float32)
    for i in range(0, S, 1000):
        sl = slice(i, min(i + 1000, S))
        sist = 0.5 * Z[sl][None, :] + np.sqrt(0.75) * Zr[:, sl][cod_rubro]
        x = np.sqrt(rho) * sist + np.sqrt(1 - rho) * rg.standard_normal((n, sl.stop - sl.start))
        out[:, sl] = x < umbral[sl][None, :]
    return out


def perdidas(w, ind, lgd):
    """Pérdida por recompra en cada escenario (MM$)."""
    return lgd * (w.astype(np.float32) @ ind)


# ----------------------------------------------------------------------------
# Barra lateral: supuestos ajustables
# ----------------------------------------------------------------------------
B_TASA, B_K, B_LGD, B_RHO = sup["tasa_fondo"], sup["costo_fondo_propio"], sup["lgd"], sup["correlacion"]
BASE_UI = dict(tasa=round(100 * B_TASA, 2), costo=round(100 * B_K, 2),
               lgd=int(round(100 * B_LGD)), rho=round(float(B_RHO), 2))
for clave, valor in BASE_UI.items():
    st.session_state.setdefault(clave, valor)


def volver_base():
    st.session_state.update(BASE_UI)


def efectivo(ui, base, escala=100.0, dec=2):
    """Con el control en su valor base se usa el valor exacto del notebook (sin redondeo)."""
    return base if round(float(ui), dec) == round(base * escala, dec) else ui / escala


st.sidebar.header("Supuestos")
st.sidebar.caption("Mueve los controles y se actualizan las secciones 1, 2 y 3.")
tasa_ui = st.sidebar.slider("Tasa del fondo (% mensual)", 0.70, 1.80, step=0.01, key="tasa",
                            help="Lo que cobra el fondo por comprarnos los documentos.")
costo_ui = st.sidebar.slider("Costo de fondo propio (% mensual)", 0.80, 2.00, step=0.01, key="costo",
                             help="Lo que le cuesta al factoring financiar un documento con recursos propios.")
lgd_ui = st.sidebar.slider("LGD: pérdida si no paga (%)", 10, 70, step=1, key="lgd",
                           help="Qué parte del monto se pierde cuando una deudora no paga.")
rho_ui = st.sidebar.slider("Correlación entre deudoras", 0.05, 0.30, step=0.05, key="rho",
                           help="Qué tanto tienden a fallar juntas las deudoras de un mismo rubro.")
st.sidebar.button("Volver a los valores base", on_click=volver_base)

R = efectivo(tasa_ui, B_TASA)
K = efectivo(costo_ui, B_K)
LGD = efectivo(lgd_ui, B_LGD)
RHO = float(rho_ui) if round(float(rho_ui), 2) != round(float(B_RHO), 2) else float(B_RHO)
lgd_base = abs(LGD - B_LGD) < 1e-12
rho_base = abs(RHO - B_RHO) < 1e-12

# Pools base
BASES = {
    "Vender todo": np.ones(n_fact, bool),
    "Lo que vendió el factoring": cand["vendido"].to_numpy(),
    "Pool óptimo": cand["en_pool_optimo"].to_numpy(),
    "Pool neutral": cand["en_pool_neutral"].to_numpy(),
}
OFICIAL = {"Vender todo": "Vender todo", "Lo que vendió el factoring": "Lo que vendió el factoring",
           "Pool óptimo": "Óptimo", "Pool neutral": "Óptimo neutral"}

riesgo = D["riesgo"]
PE_COL, ES_COL, SE_COL = riesgo.columns[0], riesgo.columns[1], riesgo.columns[2]
tabla = pd.concat([D["frontera"], D["neutral"]]).drop_duplicates("estrategia").set_index("estrategia")


def fila(nombre_pool):
    """Fila oficial (ganancia y rango) del pool en las tablas del notebook."""
    clave = {"Vender todo": "Vender todo", "Lo que vendió el factoring": "Lo que vendió el factoring",
             "Pool óptimo": "Óptimo ES ≤ 100%", "Pool neutral": "Óptimo neutral ES ≤ 100%"}[nombre_pool]
    return tabla.loc[clave]


def p10_p90(texto):
    a, b = str(texto).split("–")
    return float(a.replace(",", ".")), float(b.replace(",", "."))


# Fondos y tasa máxima (dependen de los controles)
fondos = D["fondos"].copy()
fondos["conviene"] = K > fondos["k_equilibrio"] + TOL_LIMITE
fondos["limite"] = (K - fondos["k_equilibrio"]).abs() <= TOL_LIMITE
fondos["muestra"] = fondos["documentos"] >= 5      # fondos con 1–4 documentos no entran en la recomendación
fondos_si = fondos[fondos["conviene"] & fondos["muestra"]].sort_values("tasa_fondo")["fondo"].astype(int).tolist()
fondos_no = fondos[~fondos["conviene"] & ~fondos["limite"] & fondos["muestra"]]["fondo"].astype(int).tolist()


def lista(xs):
    xs = [str(x) for x in xs]
    return "—" if not xs else (xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " y " + xs[-1])


# Pool neutral con los controles elegidos
w_neu = monto_mm * BASES["Pool neutral"]
_, _, gan_neu = ganancia_pool(w_neu, R, K)
g10, g50, g90 = rango(gan_neu)
q_neu, sd_neu = (w_neu * p1).sum(), w_neu @ dias
# Tasa máxima del fondo (la que deja la ganancia en cero) y costo propio mínimo para que valga vender.
# Si existe data/resultados/tasa_maxima.csv (tabla del notebook) se usa; si no, se estima con el pool neutral.
if (RES / "tasa_maxima.csv").exists():
    tm = pd.read_csv(RES / "tasa_maxima.csv").sort_values("k")
    t10, t50, t90 = (float(np.interp(K, tm["k"], tm[c])) for c in ["tasa_max_P10", "tasa_max_mediana", "tasa_max_P90"])
    k_min = float(np.interp(0, tm["ganancia_mediana_MM"], tm["k"]))
    TASA_ESTIMADA = False
else:
    tasa_max = K * sd_neu / q_neu
    t10, t50, t90 = rango(tasa_max)
    k_min = R * q_neu / np.median(sd_neu)
    TASA_ESTIMADA = True

es_fac = riesgo.loc["Lo que vendió el factoring", ES_COL]
es_neu = riesgo.loc["Óptimo neutral", ES_COL]
red_abs = es_neu - es_fac
red_pct = 100 * (es_neu / es_fac - 1)
if (RES / "reduccion_riesgo.csv").exists():              # reducción calculada lote a lote en el notebook
    _rr = pd.read_csv(RES / "reduccion_riesgo.csv").iloc[0]
    red_abs, red_pct = float(_rr["reduccion_ES_MM"]), float(_rr["cambio_relativo_pct"])

# ----------------------------------------------------------------------------
# Encabezado y pestañas
# ----------------------------------------------------------------------------
st.title("Venta de cartera a fondos de inversión")
st.caption("¿Qué documentos conviene vender, a qué precio mínimo y si existe selección adversa. "
           "Montos en millones de pesos (MM$); tasas en % mensual; período evaluado: mayo y junio.")

tabs = st.tabs(["1 · Decisión", "2 · Armar el pool", "3 · Precio por fondo",
                "4 · Valoración", "5 · Ganancia y riesgo", "6 · Supuestos"])

# ============================================================================
# 1. Resumen de la decisión
# ============================================================================
with tabs[0]:
    st.subheader("¿Qué conviene hacer?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tasa máxima a aceptar", pct(100 * t50, 2),
              help="Tasa mensual del fondo a la que vender deja de dar ganancia, con tu costo de fondo propio.")
    c1.caption(f"Rango P10–P90: {num(100 * t10, 2)} a {num(100 * t90, 2)} %"
               + (" · estimada con el pool neutral" if TASA_ESTIMADA else ""))
    c2.metric("Ganancia del pool neutral", f"{num(g50, 1)} MM$",
              help="Ganancia de vender el pool neutral frente a retenerlo, en mayo y junio.")
    c2.caption(f"Rango P10–P90: {num(g10, 1)} a {num(g90, 1)}")
    c3.metric("Reducción del riesgo de recompra", f"−{num(abs(red_pct), 0)} %",
              help="Pérdida en los peores escenarios (ES 97,5 %) del pool neutral frente a lo que vende hoy el factoring.")
    c3.caption(f"{num(es_neu, 1)} frente a {num(es_fac, 1)} MM$ ({num(red_abs, 1)} MM$)")
    c4.metric("Conviene vender a los fondos", lista(fondos_si),
              help="Fondos cuya tasa de equilibrio está bajo tu costo de fondo propio.")
    c4.caption("No conviene: fondo " + lista(fondos_no) if fondos_no else "Conviene con todos")

    st.markdown("#### Recomendación")
    st.markdown(
        f"1. **Selección adversa:** no hay evidencia de que el factoring venda lo peor, ni en impago ni en plazo.\n"
        f"2. **Precio:** vender solo a fondos que cobren menos de **{pct(100 * t50, 2)}** mensual "
        f"(con costo propio de {pct(100 * K, 2)}). Conviene a los fondos **{lista(fondos_si)}**"
        + (f"; no al fondo **{lista(fondos_no)}**." if fondos_no else ".") + "\n"
        f"3. **Qué vender:** el pool neutral. Reduce el riesgo de recompra en **{num(-red_pct, 0)} %** frente a lo que se "
        f"vende hoy, respeta el límite de {num(100 * sup['limite_rubro'], 0)} % por rubro y no le traslada riesgo de plazo al fondo."
    )
    st.info(f"**Deja de valer** si el costo de fondo real del factoring es menor a cerca de **{pct(100 * k_min, 2)}** mensual: "
            f"bajo ese costo, retener sale mejor que vender.")

# ============================================================================
# 2. Armar el pool
# ============================================================================
with tabs[1]:
    st.subheader("¿Cuánto vale este pool y cuánto riesgo me deja?")
    f1, f2, f3 = st.columns([2, 2, 2])
    base_sel = f1.radio("Pool de partida", list(BASES), index=3)
    rubros_todos = sorted(cand["deudorRubro"].unique())
    rub_sel = f2.multiselect("Rubros", rubros_todos, default=rubros_todos)
    pl_min, pl_max = int(cand["plazo_pactado"].min()), int(cand["plazo_pactado"].max())
    plazo_sel = f3.slider("Plazo pactado (días)", pl_min, pl_max, (pl_min, pl_max))

    mask = (BASES[base_sel] & cand["deudorRubro"].isin(rub_sel).to_numpy()
            & cand["plazo_pactado"].between(*plazo_sel).to_numpy())
    sin_filtros = (mask == BASES[base_sel]).all()

    if not mask.any():
        st.warning("Con estos filtros no queda ninguna factura. Amplía los rubros o el plazo.")
    else:
        w = monto_mm * mask
        precio, retener, gan = ganancia_pool(w, R, K)
        r10, r50, r90 = rango(retener)
        gg10, gg50, gg90 = rango(gan)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Facturas en el pool", num(mask.sum(), 0))
        m1.caption(f"Monto: {num(w.sum(), 0)} MM$")
        m2.metric("Precio que pagaría el fondo", f"{num(precio, 1)} MM$",
                  help=f"A la tasa de {pct(100 * R, 2)} mensual.")
        m2.caption(f"Tasa del fondo: {pct(100 * R, 2)}")
        m3.metric("Valor de retenerlo", f"{num(r50, 1)} MM$")
        m3.caption(f"Rango P10–P90: {num(r10, 1)} a {num(r90, 1)}")
        m4.metric("Ganancia de vender", f"{num(gg50, 1)} MM$")
        m4.caption(f"Rango P10–P90: {num(gg10, 1)} a {num(gg90, 1)}")

        gcol, rcol = st.columns([3, 2])
        with gcol:
            fig = go.Figure(go.Histogram(x=gan, nbinsx=30, marker_color=ROSADO if gg50 > 0 else AZUL,
                                         hovertemplate="Ganancia: %{x:.1f} MM$<br>Escenarios: %{y}<extra></extra>"))
            fig.add_vline(x=0, line_color=TINTA_SUAVE, line_width=1)
            fig.add_vline(x=gg50, line_color=TINTA, line_dash="dash",
                          annotation_text=f"Mediana {num(gg50, 1)}", annotation_position="top")
            titulo = (f"Vender este pool deja {num(gg50, 1)} MM$ en el escenario típico"
                      if gg50 > 0 else f"Vender este pool pierde {num(-gg50, 1)} MM$ en el escenario típico")
            estilo(fig, titulo, "Ganancia de vender frente a retener (MM$)", "Escenarios", alto=380)
            st.plotly_chart(fig, width="stretch")
            st.caption(f"En {num(100 * (gan > 0).mean(), 0)} % de los escenarios vender gana plata. "
                       f"Se usan 1.000 escenarios de pago simulados.")

        with rcol:
            ind = indicadores(RHO, D["cod_rubro"], len(D["rubros"]),
                              float(D["impago"][0]) + 0.5, float(D["impago"][1]) + 0.5)
            L = perdidas(w, ind, LGD)
            L_fac = perdidas(monto_mm * BASES["Lo que vendió el factoring"], ind, LGD)
            es_pool, es_base = es_a(L), es_a(L_fac)
            st.markdown("##### Riesgo que se queda el factoring")
            st.metric("ES de recompra (97,5 %)", f"{num(es_pool, 1)} MM$",
                      delta=f"{num(100 * (es_pool / es_base - 1), 0)} % frente a lo que vendió el factoring",
                      delta_color="off",
                      help="Pérdida promedio en el 2,5 % de los peores escenarios, cuando deudoras no pagan y el factoring recompra.")
            st.metric("Pérdida esperada", f"{num(L.mean(), 1)} MM$")
            st.caption(f"Con LGD de {num(100 * LGD, 0)} % y correlación {num(RHO, 2)}. "
                       "Es una simulación nueva: puede diferir unos pocos millones de la cifra oficial.")
            if sin_filtros and lgd_base and rho_base:
                oficial = riesgo.loc[OFICIAL[base_sel], ES_COL]
                st.caption(f"Cifra oficial (40.000 escenarios): ES {num(oficial, 1)} MM$.")

# ============================================================================
# 3. Precio por fondo
# ============================================================================
with tabs[2]:
    st.subheader("¿A qué fondo conviene venderle?")
    f = fondos.sort_values("ganancia_mediana_MM").reset_index(drop=True)
    f["etiqueta"] = [f"Fondo {int(r.fondo)} ({num(100 * r.tasa_fondo, 2)} %)"
                     + (f" · {int(r.documentos)} doc." if r.documentos < 5 else "") for r in f.itertuples()]
    fig = go.Figure()
    for nombre, color, filtro in [("Conviene vender", ROSADO, f["conviene"]),
                                  ("En el límite", AMBAR, f["limite"]),
                                  ("No conviene", AZUL, ~f["conviene"] & ~f["limite"])]:
        d = f[filtro]
        if d.empty:
            continue
        fig.add_trace(go.Bar(
            y=d["etiqueta"], x=d["ganancia_mediana_MM"], orientation="h", name=nombre, marker_color=color,
            error_x=dict(type="data", symmetric=False, color=TINTA_SUAVE, thickness=1.2,
                         array=d["ganancia_P90_MM"] - d["ganancia_mediana_MM"],
                         arrayminus=d["ganancia_mediana_MM"] - d["ganancia_P10_MM"]),
            hovertemplate="%{y}<br>Ganancia mediana: %{x:.1f} MM$<extra></extra>"))
    fig.add_vline(x=0, line_color=TINTA_SUAVE, line_width=1)
    fig.update_yaxes(categoryorder="array", categoryarray=f["etiqueta"])
    if fondos_no:
        titulo = f"Vender al fondo {lista(fondos_no)} destruye valor con un costo propio de {pct(100 * K, 2)}"
    else:
        titulo = f"Con un costo propio de {pct(100 * K, 2)}, conviene venderle a todos los fondos"
    estilo(fig, titulo, "Ganancia de vender en mayo y junio (MM$), rango P10–P90", alto=420)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Las barras muestran la ganancia con el costo de fondo de referencia ({pct(100 * B_K, 2)}). "
               "El color se actualiza con el costo de fondo propio que elijas: conviene si ese costo "
               "supera el costo de equilibrio del fondo. Entre paréntesis, la tasa mensual que cobra cada fondo.")

    t = fondos.sort_values("k_equilibrio")[["fondo", "documentos", "tasa_fondo", "k_equilibrio", "conviene", "limite"]].copy()
    t["¿Conviene?"] = np.where(t["conviene"], "Sí", np.where(t["limite"], "En el límite", "No"))
    st.dataframe(
        pd.DataFrame({"Fondo": t["fondo"].astype(int), "Documentos": t["documentos"].astype(int),
                      "Tasa del fondo (%)": 100 * t["tasa_fondo"], "Costo de equilibrio (%)": 100 * t["k_equilibrio"],
                      "¿Conviene?": t["¿Conviene?"]}),
        hide_index=True, width="stretch",
        column_config={"Tasa del fondo (%)": st.column_config.NumberColumn(format="%.2f"),
                       "Costo de equilibrio (%)": st.column_config.NumberColumn(format="%.2f")})

    vm = D["vmes"].copy()
    vm["mes"] = vm["mes_venta"].astype(str)
    fig = go.Figure(go.Scatter(x=vm["mes"], y=vm["tasa_fip_mensual"], mode="lines+markers",
                               line=dict(color=AZUL, width=2.5), marker=dict(size=8), name="Tasa que cobraron los fondos"))
    fig.add_hline(y=100 * t50, line_color=ROSADO, line_dash="dash",
                  annotation_text=f"Tasa máxima a aceptar: {num(100 * t50, 2)} %", annotation_position="top left")
    ult = vm.iloc[-1]
    comp = "bajo" if ult["tasa_fip_mensual"] < 100 * t50 else "sobre"
    estilo(fig, f"En {ult['mes']} los fondos cobraron {comp} la tasa máxima a aceptar",
           "Mes de venta", "Tasa mensual del fondo (%)", alto=360)
    st.plotly_chart(fig, width="stretch")
    st.caption("Promedio de las tasas registradas; las tasas atípicas (0 o 100) se tratan como faltantes.")

    with st.expander("Cómo pagan las deudoras de cada fondo"):
        vf = D["vfondo"]
        if {"dias_pactados", "dias_reales"}.issubset(vf.columns):
            st.dataframe(pd.DataFrame({
                "Fondo": vf["idFondoInversion"].astype(int), "Documentos pagados": vf["documentos"].astype(int),
                "Días pactados (mediana)": vf["dias_pactados"], "Días reales (mediana)": vf["dias_reales"],
                "% que paga después": vf["pct_paga_despues"], "Días extra (promedio)": vf["dias_extra_promedio"],
                "Tasa pactada (%)": vf["tasa_pactada"], "Tasa realizada (%)": vf["tasa_realizada"]}).sort_values(
                "Documentos pagados", ascending=False), hide_index=True, width="stretch")
        else:
            st.dataframe(vf, hide_index=True, width="stretch")

# ============================================================================
# 4. Valoración frente al precio pagado
# ============================================================================
with tabs[3]:
    st.subheader("¿El precio que pagaron los fondos fue razonable?")
    v = D["val"].copy()
    v["dentro"] = v["realizado_dentro_P10_P90"].astype(bool)
    pct_dentro = 100 * v["dentro"].mean()
    base_v = v["valor_mediana"]
    v["lo"] = 100 * (v["valor_P10"] - base_v) / base_v
    v["hi"] = 100 * (v["valor_P90"] - base_v) / base_v
    v["real"] = 100 * (v["valor_realizado"] - base_v) / base_v
    v["pagado"] = 100 * (v["precio_pagado"] - base_v) / base_v
    v = v.assign(ancho=v["hi"] - v["lo"]).sort_values("ancho").reset_index(drop=True)
    x = np.arange(1, len(v) + 1)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ventas valoradas", num(len(v), 0))
    k2.metric("Valor realizado dentro del rango", pct(pct_dentro, 0))
    k3.metric("Precio pagado por los fondos", f"{num(v['precio_pagado'].sum() / 1e6, 1)} MM$")
    k4.metric("Valor realizado", f"{num(v['valor_realizado'].sum() / 1e6, 1)} MM$")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.repeat(x, 3), y=np.column_stack([v["lo"], v["hi"], np.full(len(v), np.nan)]).ravel(),
                             mode="lines", line=dict(color=GRIS, width=4), name="Rango simulado P10–P90", hoverinfo="skip"))
    dentro = v["dentro"].to_numpy()
    fig.add_trace(go.Scatter(x=x[dentro], y=v["real"][dentro], mode="markers", name="Valor realizado, dentro del rango",
                             marker=dict(color=ROSADO, size=8), customdata=v["idVentaCarteraFip"][dentro],
                             hovertemplate="Venta %{customdata}<br>Realizado: %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=x[~dentro], y=v["real"][~dentro], mode="markers", name="Valor realizado, fuera del rango",
                             marker=dict(color=AMBAR, size=8), customdata=v["idVentaCarteraFip"][~dentro],
                             hovertemplate="Venta %{customdata}<br>Realizado: %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=v["pagado"], mode="markers", name="Precio que pagó el fondo",
                             marker=dict(color=AZUL, size=7, symbol="diamond"), customdata=v["idVentaCarteraFip"],
                             hovertemplate="Venta %{customdata}<br>Precio pagado: %{y:.1f} %<extra></extra>"))
    fig.add_hline(y=0, line_color=TINTA_SUAVE, line_width=1)
    estilo(fig, f"El valor realizado cae dentro del rango simulado en el {num(pct_dentro, 0)} % de las ventas",
           f"{len(v)} ventas de mayo y junio, ordenadas por el ancho de su rango",
           "Diferencia con el valor simulado mediano (%)", alto=450)
    fig.update_xaxes(showticklabels=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Cada punto compara, para una venta real, el valor para el fondo con los días reales de pago "
               "y el precio que pagó, frente a la mediana de la simulación.")

    with st.expander("Detalle por venta (MM$)"):
        st.dataframe(pd.DataFrame({
            "Venta": v["idVentaCarteraFip"].astype(int), "Documentos": v["documentos"].astype(int),
            "Precio pagado": v["precio_pagado"] / 1e6, "Valor realizado": v["valor_realizado"] / 1e6,
            "Simulado P10": v["valor_P10"] / 1e6, "Simulado mediana": v["valor_mediana"] / 1e6,
            "Simulado P90": v["valor_P90"] / 1e6, "Dentro del rango": np.where(v["dentro"], "Sí", "No")}),
            hide_index=True, width="stretch",
            column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                           ["Precio pagado", "Valor realizado", "Simulado P10", "Simulado mediana", "Simulado P90"]})

# ============================================================================
# 5. Frontera ganancia–riesgo y sensibilidad
# ============================================================================
with tabs[4]:
    st.subheader("¿Cuánta ganancia da cada estrategia y cuánto riesgo deja?")
    estrategias = [("Vender todo", "Vender todo", "Vender todo", GRIS),
                   ("Lo que vendió el factoring", "Lo que vendió el factoring", "Lo que vendió el factoring", AZUL),
                   ("Óptimo", "Óptimo ES ≤ 100%", "Óptimo", GRIS),
                   ("Pool neutral", "Óptimo neutral ES ≤ 100%", "Óptimo neutral", ROSADO)]
    fig = go.Figure()
    puntos = {}
    for nombre, clave, idx, color in estrategias:
        r_ = tabla.loc[clave]
        p10, p90 = p10_p90(r_["ganancia_P10_P90"])
        es_x, se_x, gan_y = riesgo.loc[idx, ES_COL], riesgo.loc[idx, SE_COL], r_["ganancia_MM"]
        puntos[nombre] = (es_x, gan_y)
        fig.add_trace(go.Scatter(
            x=[es_x], y=[gan_y], mode="markers+text", name=nombre, text=[nombre], textposition="top center",
            textfont=dict(color=ROSADO if nombre == "Pool neutral" else TINTA),
            marker=dict(color=color, size=14, line=dict(color="white", width=2)),
            error_y=dict(type="data", symmetric=False, array=[p90 - gan_y], arrayminus=[gan_y - p10],
                         color=color, thickness=1.5),
            error_x=dict(type="data", array=[1.96 * se_x], color=color, thickness=1.5),
            hovertemplate=f"{nombre}<br>ES: {es_x:.1f} MM$<br>Ganancia: {gan_y:.1f} MM$<extra></extra>"))
    fx, fy = puntos["Lo que vendió el factoring"], puntos["Pool neutral"]
    fig.add_annotation(x=fy[0], y=fy[1], ax=fx[0], ay=fx[1], xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=2, arrowcolor=ROSADO, text="")
    fig.update_layout(showlegend=False)
    estilo(fig, f"El pool neutral baja el riesgo un {num(-red_pct, 0)} % frente a lo que vendió el factoring",
           "Riesgo: ES 97,5 % de la pérdida por recompras (MM$) · más a la izquierda es menos riesgo",
           "Ganancia mediana (MM$)", alto=470)
    st.plotly_chart(fig, width="stretch")
    st.caption("Barras verticales: ganancia P10–P90. Barras horizontales: intervalo del 95 % del ES (40.000 escenarios).")

    st.markdown("##### Comparación de estrategias")
    dex = D["neutral"].set_index("estrategia")["dias_extra_esperados"] if "dias_extra_esperados" in D["neutral"] else {}
    filas = []
    for nombre, clave, idx, _ in estrategias:
        r_ = tabla.loc[clave]
        filas.append({"Estrategia": nombre, "Facturas": int(r_["facturas"]), "Monto (MM$)": r_["monto_MM"],
                      "Ganancia mediana (MM$)": r_["ganancia_MM"], "Ganancia P10–P90 (MM$)": r_["ganancia_P10_P90"],
                      "Pérdida esperada (MM$)": riesgo.loc[idx, PE_COL],
                      "ES 97,5 % (MM$)": f"{num(riesgo.loc[idx, ES_COL], 1)} ± {num(riesgo.loc[idx, SE_COL], 1)}",
                      "Máximo por rubro": r_["max_rubro"],
                      "Días extra esperados": dex.get(clave, np.nan) if len(dex) else np.nan})
    st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch",
                 column_config={"Monto (MM$)": st.column_config.NumberColumn(format="%.0f"),
                                "Ganancia mediana (MM$)": st.column_config.NumberColumn(format="%.1f"),
                                "Pérdida esperada (MM$)": st.column_config.NumberColumn(format="%.1f"),
                                "Días extra esperados": st.column_config.NumberColumn(format="%.2f")})

    st.markdown("##### ¿Cambia la recomendación si cambian los supuestos?")
    s = D["sens"]
    st.dataframe(pd.DataFrame({
        "Correlación": s["correlacion"], "Límite por rubro": s["limite_rubro"],
        "Ganancia factoring (MM$)": s["ganancia_factoring"], "Ganancia pool neutral (MM$)": s["ganancia_neutral"],
        "ES factoring (MM$)": s["ES_factoring"], "ES pool neutral (MM$)": s["ES_neutral"],
        "Cambio en el ES": s["cambio_ES"], "Máximo por rubro (neutral)": s["max_rubro_neutral"]}),
        hide_index=True, width="stretch",
        column_config={"Correlación": st.column_config.NumberColumn(format="%.2f"),
                       "Ganancia factoring (MM$)": st.column_config.NumberColumn(format="%.1f"),
                       "Ganancia pool neutral (MM$)": st.column_config.NumberColumn(format="%.1f"),
                       "ES factoring (MM$)": st.column_config.NumberColumn(format="%.1f"),
                       "ES pool neutral (MM$)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Esta tabla sirve para comparar cambios relativos, no para citar el ES (usa 1.000 escenarios).")

    with st.expander("Pool óptimo con distintos topes de riesgo"):
        st.dataframe(D["frontera"], hide_index=True, width="stretch")

# ============================================================================
# 6. Supuestos y validación
# ============================================================================
with tabs[5]:
    st.subheader("¿Qué supuestos hay detrás y qué tan confiable es el modelo?")
    st.dataframe(pd.DataFrame({
        "Supuesto": ["Tasa mensual del fondo de referencia", "Costo de fondo propio (mensual)", "Tasa de impago real",
                     "Pérdida si no paga (LGD)", "Correlación entre deudoras", "Nivel del ES",
                     "Límite por deudora", "Límite por rubro"],
        "Valor": [pct(100 * sup["tasa_fondo"], 2), pct(100 * sup["costo_fondo_propio"], 2),
                  pct(100 * sup["impago_real"], 2), pct(100 * sup["lgd"], 0), num(sup["correlacion"], 2),
                  pct(100 * sup["alfa_es"], 1), pct(100 * sup["limite_deudora"], 0), pct(100 * sup["limite_rubro"], 0)],
        "Por qué se eligió": [
            "Promedio de lo que cobraron los fondos en mayo y junio, ponderado por monto y días.",
            "Costo de fondo de las operaciones del factoring, ponderado por monto financiado.",
            "Documentos que siguen sin pagar tras 120 días o más desde el vencimiento (impago real, no solo mora).",
            "Caso base conservador: se pierde menos de la mitad del monto cuando no pagan.",
            "Las deudoras de un mismo rubro tienden a fallar juntas, pero en grado moderado.",
            "Promedio del 2,5 % de los peores escenarios.",
            "Ninguna deudora puede pesar más de este porcentaje del pool.",
            "Ningún rubro puede pesar más de este porcentaje del pool."]}),
        hide_index=True, width="stretch")

    wf = D["wf"].copy()
    wf["mes"] = pd.to_datetime(wf["mes_evaluado"].astype(str) + "-01").dt.month.map(
        {1: "Ene", 2: "Feb", 3: "Mar", 4: "Abr", 5: "May", 6: "Jun", 7: "Jul", 8: "Ago", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dic"})
    gana = int((wf["C_Cox"] > wf["C_KM"]).sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("C-index promedio, modelo Cox", num(wf["C_Cox"].mean(), 3))
    c2.metric("C-index promedio, Kaplan-Meier", num(wf["C_KM"].mean(), 3))
    c3.metric("Meses en que el Cox gana", f"{gana} de {len(wf)}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=wf["mes"], y=wf["C_Cox"], mode="lines+markers", name="Cox (con historial de la deudora)",
                             line=dict(color=ROSADO, width=2.5), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=wf["mes"], y=wf["C_KM"], mode="lines+markers", name="Kaplan-Meier por plazo (referencia)",
                             line=dict(color=AZUL, width=2.5), marker=dict(size=8)))
    fig.update_yaxes(range=[0.55, 0.75])
    estilo(fig, f"El modelo de pago ordena mejor que la referencia en {gana} de {len(wf)} meses",
           "Mes evaluado (se entrena con todos los meses anteriores)", "C-index (0,5 = azar; 1 = perfecto)", alto=380)
    st.plotly_chart(fig, width="stretch")
    st.caption("Validación mes a mes: cada mes se reentrena solo con la información disponible antes de ese mes.")

    with st.expander("Detalle de la validación"):
        st.dataframe(wf.drop(columns=["mes"]), hide_index=True, width="stretch")
