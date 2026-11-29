# Proyecto 4 — Venta de cartera a fondos de inversión: qué vender y a qué precio

Finanzas Computacionales · Magíster en Business Analytics UAI · 2026

**Decisión de negocio:** qué documentos conviene vender a los fondos de inversión privados (FIP), a qué precio mínimo, y si existe selección adversa en lo que se vende hoy.

## Recomendación

1. **Regla de decisión por costos:** vender si *tasa del fondo × días pactados < costo de fondo propio × días esperados hasta el pago*. En la práctica, vender si la tasa del fondo es menor a ~95 % del costo de fondo propio: con 1,51 % mensual, la tasa máxima es **1,45 %** [1,38–1,51]. Priorizar los fondos 2, 6, 14 y 3; no vender al fondo 4 (ganancia mediana −2,18 MM); el fondo 8 es indiferente. Los fondos 9 y 11 tienen muy pocos documentos para recomendarlos.
2. **Qué vender:** el pool neutral por plazo, con límites de 30 % por rubro y 10 % por deudora. Reduce el ES al 97,5 % de 254,5 a 218,0 MM: −36,7 MM [34,7–38,6], o −14 %, a cambio de 2,6 MM menos de ganancia cada dos meses, y no le traslada al fondo riesgo de plazo que no observa.
3. **Selección adversa:** no hay evidencia robusta de que se venda sistemáticamente la cartera de peor crédito. Dentro de una misma deudora, el OR es 1,44 [0,86–2,39].
4. **Valoración económica:** el precio que pagan los fondos es justo en promedio (pagado 8.473,6 MM; realizado 8.466,8 MM) y vender lo de mayo y junio generó 34,5 MM [27,7–41,2] frente a retener.
5. **Deja de valer** si el costo de fondo real del factoring es menor a ~1,17 % mensual. La confianza es moderada para la reducción de riesgo del pool neutral y menor para la regla de precio, porque 1,51 % es el costo cobrado al cedente y no necesariamente el costo real del factoring.

## Qué explica el momento del pago (SHAP)

En el modelo de Cox el log del riesgo es lineal, así que el SHAP de cada variable es exacto: coeficiente × (valor − promedio del entrenamiento). Además se mide la importancia por permutación sobre el C-index de mayo y junio.

- El **tramo de plazo** domina: al desordenarlo, el C-index cae 0,127. No tiene SHAP porque es el estrato del modelo.
- Le siguen el **atraso previo de la deudora** (SHAP medio 0,173; caída del C-index 0,027) y que la **deudora no tenga historial** (0,161; 0,022).
- El monto aparece en el modelo (SHAP 0,078), pero al desordenarlo el C-index mejora 0,013: fuera de muestra no ayuda. Se mantuvo para no elegir variables mirando la prueba.

> Repositorio privado. Los datos son de uso exclusivo del curso: no se publican ni se suben a repositorios públicos. El extracto local (`data/`) va incluido como respaldo; el archivo `.env` con credenciales **nunca** se sube.

## Estructura

```
proyecto4-fip/
├── README.md
├── pyproject.toml / uv.lock   entorno fijado con uv
├── .env.example               nombres de las credenciales, sin valores
├── .gitignore                 excluye .env (los datos sí se suben: el repo es privado)
├── main.py                    punto de entrada: corre el análisis y las figuras de punta a punta
├── app.py                     dashboard (Streamlit)
├── verificar_cifras.py        compara las cifras del dashboard con las del informe
├── entregables/               informe final (Word y PDF) y presentación (PDF)
├── src/extraer_datos.py       descarga el extracto de la base solo si falta alguna tabla
├── notebooks/
│   ├── analisis.ipynb         versión local de FINANZAS_FINAL (FINANZAS_FINAL-2)
│   ├── analisis_colab.ipynb   FINANZAS_FINAL tal cual se corrió en Colab, con sus salidas
│   └── figuras.ipynb          versión local de FIGURAS_FINANZAS: todas las figuras y tablas del informe
└── data/
    ├── raw/                   extracto local (19 tablas en parquet)
    ├── processed/             base limpia a nivel de documento (8.739 documentos)
    ├── resultados/            salidas del análisis (las usan el dashboard y el notebook de figuras)
    ├── figuras/               las 9 figuras del informe
    └── tablas/                tablas del informe (t1 a t9)
```

### Diferencias entre la versión local y la de Colab

`analisis.ipynb` es idéntico a `analisis_colab.ipynb` salvo en estos puntos:

1. Lee las credenciales con `load_dotenv()` desde `.env`, y solo si falta alguna tabla en `data/raw`.
2. Trabaja en la carpeta del repositorio en vez de Google Drive, sin `!pip install`.
3. Guarda en `data/resultados` tres resultados que en Colab solo se imprimen, para el notebook de figuras y el dashboard:
   - `shap_valores.parquet`, `shap_importancia.csv` y `shap_ejemplo.csv`: SHAP del modelo de pago (figuras 7, 8 y 9).
   - `tasa_maxima.csv`: tasa máxima del fondo y ganancia de vender según el costo de fondo propio (0,80 % a 2,00 %).
   - `reduccion_riesgo.csv` y `es_por_lote.csv`: reducción del ES del pool neutral frente a lo vendido, calculada lote a lote (−36,7 MM [−38,6 – −34,7]).

   Son celdas nuevas que no cambian ningún cálculo.

Corriendo la versión local sobre el extracto de `data/raw`, todas las salidas de `data/resultados` y `data/tablas` coinciden con las de Colab. Cada simulación tiene semilla fija.

### Figuras del informe

| Figura del informe | Archivo en `data/figuras/` |
|---|---|
| 1. Mora de los documentos vendidos y retenidos | `1_mora_vendidos_retenidos.png` |
| 2. Pago acumulado por tramo de plazo (Kaplan–Meier) | `6_kaplan_meier_plazo.png` |
| 3. C-index mensual: Cox frente a Kaplan–Meier | `2_cindex_walk_forward.png` |
| 4. Aportes SHAP por variable | `7_shap_resumen.png` |
| 5. Importancia global según SHAP | `9_shap_importancia.png` |
| 6. Explicación SHAP de una factura | `8_shap_una_factura.png` |
| 7. Backtest de valoración | `3_backtest_valoracion.png` |
| 8. Ganancia de vender a cada fondo | `4_ganancia_por_fondo.png` |
| 9. Ganancia y riesgo de las estrategias | `5_ganancia_riesgo.png` |

## Cómo correrlo

```bash
uv sync                               # 1. crea el entorno
cp .env.example .env                  # 2. solo si hay que volver a bajar datos: completar credenciales
uv run python main.py                 # 3. corre el análisis y las figuras de punta a punta (~1 minuto)
uv run streamlit run app.py           # 4. abre el dashboard
```

El extracto local ya viene en `data/raw`, así que el análisis corre aunque no haya conexión a la base.

## Supuestos y limitaciones

| Parámetro | Caso base |
|---|---|
| Período de datos | Enero a octubre de 2026; corte de pago 22-10-2026 |
| Etiqueta de mora | Más de 30 días de atraso o impago al corte; vencimientos hasta el 22-09-2026 |
| Entrenamiento / evaluación | Enero–abril / mayo–junio; walk-forward mensual de marzo a agosto |
| Modelo de pago | Kaplan–Meier por tramo (benchmark) y Cox estratificado por plazo, con censura a la derecha |
| Costo de fondo propio | 1,51 % mensual (pp_cfondo ponderado por monto) |
| Impago real | 1,19 % [0,85–1,64] |
| LGD | 45 % (se prueba 20 %, 45 % y 60 %) |
| Correlación por rubro | 0,15 (se prueba 0,05, 0,15 y 0,30) |
| Límites del pool | 10 % por deudora y 30 % por rubro (se prueba 40 %) |
| Riesgo de cola | ES al 97,5 % con 40.000 escenarios |

Limitaciones principales: la base cubre solo diez meses; el 49 % del monto candidato no tiene rubro de deudora; 81 tasas del fondo registradas como 0 o 100 se tratan como faltantes; el impago y el costo propio se calibraron con toda la muestra.

## Integrantes

Isabella Calcagno · Carolina González · Camila Órdenes · Karina Villagra
