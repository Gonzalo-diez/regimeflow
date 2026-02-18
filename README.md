# RegimeFlow
- 25/11/2025
RegimeFlow es un motor independiente de análisis macroeconómico diseñado para identificar
regímenes económicos (expansión, desaceleración, recesión, recuperación) utilizando datos
reales de la economía estadounidense y mercados globales.

El modelo inicial (v1) utiliza clustering no supervisado (KMeans) sobre features macro semanales
para detectar patrones estructurales del ciclo económico.

## Objetivo
- Detectar en qué fase del ciclo económico estamos hoy.
- Analizar el comportamiento histórico de activos (ej. S&P 500) en cada régimen.
- Generar un dataset estructurado con etiquetas de régimen para proyectos externos.

## Arquitectura del Proyecto
- `regimeflow_v1.py` → Pipeline completo: descarga de datos, features, clustering, salida.
- `config.py` → Parámetros de entorno, fechas, claves y definiciones.
- `data/` → Series crudas descargadas desde FRED y Yahoo Finance.
- `outputs/` → Regímenes semanales generados, estadísticas y reportes.
- `notebooks/` → Exploración, validación y prototipos.

## Roadmap
- **v1**: KMeans + features base → detectar regímenes globales.
- **v2**: Gaussian Mixture Models + PCA + stability testing.
- **v3**: Hidden Markov Models (HMM) + transiciones entre regímenes.

RegimeFlow es totalmente independiente del proyecto Kraken u otros sistemas de trading.

# Nuevo RegimeFlow
- 12/12/2025
RegimeFlow pasara de ser un motor independiente de análisis macroeconomico a pasar
a ser un motor independiente de análisis de mercado