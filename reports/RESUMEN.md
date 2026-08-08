# CriptoLens — Resumen de resultados (núcleo analítico)

## Decisión final: NO PROCEDE el despliegue del componente predictivo

Tras tres intentos rigurosos e independientes (clasificadores de ML con features técnicas base,
los mismos clasificadores con sentimiento de mercado y más indicadores, y un sistema de reglas
con abstención evaluado en dos horizontes), **ninguno demuestra una ventaja real y sostenida
sobre la línea base ingenua**. En aplicación directa del "criterio de renuncia declarado desde el
inicio" (sección 1.3 del plan), el componente predictivo de tendencia de BTC **no se pone en
marcha**, ni como señal de comité ni como prototipo de trading.

Esto no invalida el proyecto: el componente descriptivo (EDA + segmentación K-Means, silueta
0.549) sí cumplió su criterio de éxito y es el entregable de valor de esta iteración. El intento
predictivo, documentado con el mismo rigor que un resultado positivo, es evidencia útil en sí
misma — descarta con confianza razonable que los indicadores técnicos + sentimiento contengan
señal explotable en esta ventana de datos, y evita que la fintech (real o hipotética) opere con
una falsa sensación de certeza cuantitativa.

Ejecutado el 2026-08-08 sobre ~3 años de datos diarios (2023-08-08 a 2026-08-08) de 20 activos
(15 criptoactivos + S&P 500, Nasdaq, oro, DXY y bono a 10 años) descargados de Yahoo Finance.

## 1. Segmentación K-Means (riesgo-retorno)

- k seleccionado por coeficiente de silueta: **k=3** (silueta = 0.549, supera el umbral de 0.45
  del criterio de éxito del plan).
- **Clúster 0** (5 activos: S&P 500, Nasdaq, oro, DXY, bono 10Y): baja volatilidad (~15-21 %
  anualizada), retorno moderado, baja correlación con BTC. El grupo de "refugio/tradicional".
- **Clúster 1** (14 activos: BTC, ETH, BNB y la mayoría de altcoins): alta volatilidad (~47-90 %
  anualizada), drawdowns severos (hasta -93 %), correlación alta con BTC (0.6-0.8). El núcleo
  cripto.
- **Clúster 2** (1 activo: TRX-USD): aislado por una curtosis extrema (453), producto de uno o
  más saltos de precio atípicos en la muestra — requiere revisión manual antes de usarse en
  producción (posible error de datos o evento real de mercado que merece anotarse aparte).

Archivos: `reports/segmentacion_kmeans.csv`, `reports/caracterizacion_clusters.csv`.

## 2. Clasificador de tendencia diaria de BTC-USD

Walk-forward con 12 ventanas de prueba de 21 días cada una, embargo de 1 día, sobre 1,036 días
con features completas.

| Modelo | Accuracy | F1 | MCC | Ventaja vs. línea base |
|---|---|---|---|---|
| Regresión logística | 50.8% | 0.504 | 0.052 | **+2.4 pp** |
| XGBoost | 46.8% | 0.511 | -0.027 | -1.6 pp |
| Random Forest | 45.2% | 0.392 | -0.025 | -3.2 pp |

**Ninguno de los tres modelos alcanza el umbral mínimo definido en el plan** (accuracy y F1 ≥
0.58, ventaja ≥ 3 puntos porcentuales sostenida). La regresión logística es la más cercana, con
una ventaja de +2.4 pp que no llega al umbral y que, dado el tamaño de la muestra, es
estadísticamente indistinguible de ruido.

La prueba de fuga temporal (etiquetas permutadas al azar) dio accuracy ≈ 0.468, es decir, en
línea con el azar — **no hay evidencia de fuga de información en las features**, lo que descarta
que el mal desempeño se deba a un error de construcción y confirma que el problema es
genuinamente difícil.

Archivos: `reports/resultados_modelos_btc.csv`, `reports/walkforward_detalle_*.csv`.

## 2.1 Segundo intento: features enriquecidas (Fear & Greed Index + más indicadores)

Se agregaron, de forma legítima (no ajustadas contra el resultado del test), las fuentes que la
model card del propio plan declaraba ausentes: el Fear & Greed Index (`alternative.me`, gratuito)
como proxy de sentimiento, y más indicadores técnicos (Bollinger %B y ancho de banda, ATR,
estocástico %K, ROC a 3 y 14 días).

| Modelo | Accuracy | F1 | MCC | Ventaja vs. línea base |
|---|---|---|---|---|
| Regresión logística | 48.4% | 0.446 | 0.012 | +0.0 pp |
| XGBoost | 48.0% | 0.494 | -0.003 | -0.4 pp |
| Random Forest | 46.8% | 0.415 | -0.025 | -1.6 pp |

**Sin mejora real.** Una primera corrida sin escalar las features de la regresión logística dio
+3.97pp de ventaja (por encima del umbral de 3pp) — pero era un artefacto: el optimizador no
convergía (`ConvergenceWarning`) por falta de estandarización. Al corregirlo con
`StandardScaler`, la ventaja se esfumó a 0.0pp. Es un recordatorio concreto de por qué el plan
exige tanta disciplina de validación: un resultado que "mejora" merece más sospecha, no menos,
hasta que se descarta como artefacto metodológico.

Con dos intentos honestos (features técnicas base, y features + sentimiento) convergiendo al
mismo resultado — ningún modelo bate la línea base —, seguir intentando combinaciones hasta que
alguna "gane" por azar en esta misma muestra de prueba sería *data snooping*, no evidencia real.
Archivos: `reports/resultados_modelos_btc.csv` (sobrescrito con esta segunda corrida).

## 2.2 Tercer intento: sistema de reglas con abstención, multi-horizonte

Siguiendo el propio "criterio de renuncia" del plan, se implementó la vía de degradación
controlada: en vez de un clasificador de ML que opina todos los días, un sistema de votación
entre 3 indicadores (tendencia MA7/MA21, momentum MACD, reversión RSI) que solo emite señal
cuando al menos 2 de 3 coinciden, y se abstiene el resto de los días. Se evaluó en dos
horizontes decididos de antemano (1 día y 5 días), sin ajustar el umbral de votos ni el
horizonte después de ver el resultado.

| Horizonte | Cobertura (días con señal) | Accuracy con señal | Ventaja vs. línea base |
|---|---|---|---|
| 1 día | 58% (637 días) | 51.3% | +2.4 pp |
| 5 días | 58% (634 días) | 49.5% | -2.2 pp |

Mismo patrón que con los modelos de ML: en el horizonte de 1 día hay una ventaja pequeña
(+2.4pp) que no llega al umbral de 3pp, y en 5 días la señal es directamente peor que la línea
base. La abstención (no forzar opinión todos los días) no rescató una ventaja real — el
problema no es que el clasificador "opine de más", es que los indicadores técnicos, incluso en
consenso, no cargan información suficiente sobre la dirección futura del precio en esta
muestra. Archivo: `reports/resultados_sistema_reglas.csv`.

## 3. Lectura honesta del resultado

Esto es exactamente el escenario que el propio plan de proyecto anticipó como posible en su
"criterio de renuncia declarado desde el inicio" (sección 1.3 del informe): con las features
técnicas estándar (RSI, MACD, medias móviles, volatilidad, beta) sobre esta ventana de datos, el
modelo no logra una ventaja sostenida sobre predecir siempre la clase mayoritaria. No es un fallo
de implementación — la prueba de fuga temporal lo confirma — sino el resultado esperable de un
problema con baja separabilidad intrínseca, consistente con la literatura citada en el propio
informe (accuracy de dirección diaria de BTC reportada típicamente entre 50-60%).

Según el criterio ya definido por el proyecto, el paso siguiente correcto **no es** seguir
ajustando hiperparámetros hasta que un modelo "gane" por azar en esta muestra (eso sería
sobreajuste/data snooping), sino:

1. ~~Degradar el componente predictivo a un sistema de alertas basado en reglas y umbrales de
   volatilidad~~ — **intentado (sección 2.2)**: tampoco supera la línea base, ni a 1 día ni a 5 días.
2. ~~Enriquecer las features con fuentes que el propio plan reconoce como ausentes~~ —
   **intentado (sección 2.1)**: Fear & Greed Index + Bollinger/ATR/estocástico/ROC tampoco lo
   logran.
3. **Aceptar el resultado descriptivo** (EDA + clustering, que sí cumplió su criterio de éxito)
   como el entregable de valor de esta iteración, y documentar los tres intentos predictivos
   como un resultado negativo pero riguroso y triangulado — también válido académicamente, y más
   honesto que forzar un cuarto intento.

Tres enfoques metodológicamente distintos (clasificadores de ML con dos conjuntos de features, y
un sistema de reglas con abstención en dos horizontes) convergen en la misma conclusión: no hay
señal explotable en indicadores técnicos + sentimiento para la dirección diaria o semanal de BTC
en esta ventana de 3 años. Esa convergencia es, en sí misma, una evidencia más fuerte que
cualquier resultado aislado — y es exactamente el tipo de hallazgo negativo que el diseño
riguroso del proyecto (walk-forward, prueba de fuga temporal, línea base explícita) estaba
pensado para producir de forma confiable en lugar de ocultar.

## Qué se construyó

```
criptolens/
├── src/criptolens/
│   ├── ingest/yahoo.py         # descarga OHLCV de 20 activos vía yfinance
│   ├── features/
│   │   ├── technical.py        # RSI, MACD, volatilidad, beta, correlaciones (sin fuga temporal)
│   │   └── build.py            # ensambla la tabla de features diaria
│   ├── eda.py                  # retornos, volatilidad, drawdowns, correlaciones
│   └── models/
│       ├── segmentation.py     # K-Means riesgo-retorno
│       └── train.py            # clasificador BTC walk-forward + prueba de fuga temporal
├── data/{raw,processed}/
└── reports/
```
