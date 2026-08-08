# CriptoLens

Pipeline de ciencia de datos para caracterizar 20 activos (15 criptoactivos + 5 referentes
bursátiles) por perfil riesgo-retorno, y para poner a prueba, con rigor, si la dirección diaria
de Bitcoin se puede predecir con indicadores técnicos y de sentimiento de mercado.

Proyecto de la Maestría en Ciencia de Datos (UNAB), desarrollado bajo la metodología
CRISP-ML(Q).

## Resultado en una frase

**El componente descriptivo funcionó (segmentación K-Means, silueta 0.549); el componente
predictivo no se puso en producción**, porque tres enfoques metodológicamente independientes
(clasificadores de ML, clasificadores con sentimiento de mercado, y un sistema de reglas con
abstención en dos horizontes) no lograron una ventaja real y sostenida sobre la línea base
ingenua. Ver el detalle completo en [`reports/RESUMEN.md`](reports/RESUMEN.md).

Esto no es un proyecto fallido: es un ejemplo de por qué la validación rigurosa (walk-forward,
prueba de fuga temporal, línea base explícita) existe — para que un resultado negativo se pueda
distinguir de un error de implementación, y para no desplegar en producción un modelo que no
tiene ventaja real.

## Estructura

```
criptolens/
├── src/criptolens/
│   ├── ingest/
│   │   ├── yahoo.py         # descarga OHLCV de 20 activos vía yfinance
│   │   └── sentiment.py     # descarga el Fear & Greed Index (alternative.me)
│   ├── features/
│   │   ├── technical.py     # RSI, MACD, Bollinger, ATR, estocástico, beta, correlaciones
│   │   └── build.py         # ensambla la tabla de features diaria (sin fuga temporal)
│   ├── eda.py                # retornos, volatilidad, drawdowns, correlaciones
│   └── models/
│       ├── segmentation.py   # K-Means riesgo-retorno
│       ├── train.py          # clasificadores de tendencia BTC, walk-forward + prueba de fuga
│       └── rules.py          # sistema de reglas con abstención, multi-horizonte
├── data/{raw,processed}/     # no versionado; se regenera con los scripts de arriba
└── reports/
    ├── RESUMEN.md             # hallazgos completos, en orden cronológico
    └── instagram/             # piezas gráficas de divulgación del proyecto
```

## Cómo reproducirlo

```bash
pip install -r requirements.txt

python -m criptolens.ingest.yahoo        # descarga precios (data/raw/)
python -m criptolens.ingest.sentiment    # descarga Fear & Greed Index
python -m criptolens.features.build      # construye features_daily.parquet

python -m criptolens.eda                 # riesgo-retorno + correlaciones
python -m criptolens.models.segmentation # clustering K-Means
python -m criptolens.models.train        # clasificadores + validación walk-forward
python -m criptolens.models.rules        # sistema de reglas con abstención
```

Todos los comandos deben ejecutarse desde la raíz del proyecto con `src/` en el `PYTHONPATH`
(o instalando el paquete en modo editable).

## Metodología, en breve

- **Sin fuga temporal**: todas las ventanas móviles son *trailing* (terminan en la fecha de la
  fila); se corrió una prueba explícita con etiquetas permutadas al azar para confirmarlo.
- **Validación walk-forward**: ventanas expansivas con embargo de 1 día entre entrenamiento y
  prueba — nunca partición aleatoria, que en series financieras infla las métricas por fuga de
  información del futuro.
- **Línea base explícita**: todo modelo se compara contra predecir siempre la clase mayoritaria,
  y el criterio de éxito exige superarla por un margen sostenido, no solo en promedio.
- **Criterio de renuncia declarado desde el inicio**: si el modelo no supera la línea base, el
  proyecto documenta el resultado negativo en vez de forzar una versión "ganadora" ajustada al
  conjunto de prueba (lo que sería *data snooping*).

## Licencia y datos

Datos de mercado vía [Yahoo Finance](https://finance.yahoo.com/) (librería `yfinance`) y el
[Fear & Greed Index](https://alternative.me/crypto/fear-and-greed-index/) de alternative.me,
ambos de acceso gratuito. Uso educativo/académico — no constituye asesoría de inversión.
