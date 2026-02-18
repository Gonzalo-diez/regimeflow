"""
regime_reports.py

Módulo para generar reportes legibles de los regímenes macro detectados
por los modelos de RegimeFlow (HMM, GMM, etc.).

Funcionalidades principales:
- Resumen del régimen actual (id, probabilidad, stats históricas).
- Estadísticas por régimen (media, volatilidad, drawdown típico).
- Matriz de transición entre regímenes.
- Export a markdown/archivo.

Uso como script:

    python -m src.analysis.regime_reports \
        --input data/outputs/weekly_regimes_v4.parquet \
        --output data/outputs/regime_report_latest.md

"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# -------------------------------------------------------------------------
# Dataclasses para estructurar la info del reporte
# -------------------------------------------------------------------------


@dataclass
class RegimeStats:
    regime: int
    count: int
    freq: float
    mean_return: float
    vol_return: float
    median_return: float
    max_drawdown: float


@dataclass
class CurrentRegimeSummary:
    date: pd.Timestamp
    regime: int
    regime_prob: float
    mean_return: float
    vol_return: float
    historical_freq: float
    comment: str


# -------------------------------------------------------------------------
# Funciones núcleo
# -------------------------------------------------------------------------


def load_regime_data(path: str | Path,
                     date_col: str = "date") -> pd.DataFrame:
    """
    Carga el dataset de regímenes desde parquet/csv.
    - Si existe la columna `date_col`, la usa.
    - Si no, pero el índice es datetime, usa el índice como fecha.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path}")

    # Leer según extensión
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Formato no soportado: {path.suffix}")

    # Caso 1: la fecha ya es una columna
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])

    # Caso 2: la fecha está en el índice (DatetimeIndex / PeriodIndex)
    elif isinstance(df.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        df = df.copy()
        df[date_col] = pd.to_datetime(df.index)

    else:
        raise KeyError(
            f"La columna de fecha '{date_col}' no está en el dataset "
            f"y el índice no es datetime. Columnas disponibles: {list(df.columns)}"
        )

    # Ordenar por fecha y resetear índice numérico
    df = df.sort_values(date_col).reset_index(drop=True)
    return df


def compute_regime_stats(
    df: pd.DataFrame,
    regime_col: str = "regime",
    return_col: str = "spx_ret_1w",
) -> List[RegimeStats]:
    """
    Calcula estadísticas básicas por régimen.

    Args:
        df: DataFrame con columnas de régimen y retorno.
        regime_col: nombre de la columna de régimen.
        return_col: nombre de la columna de retorno semanal.

    Returns:
        Lista de RegimeStats (uno por régimen).
    """
    if regime_col not in df.columns:
        raise KeyError(f"Columna de régimen '{regime_col}' no encontrada.")
    if return_col not in df.columns:
        raise KeyError(f"Columna de retorno '{return_col}' no encontrada.")

    total_count = len(df)
    results: List[RegimeStats] = []

    for regime, g in df.groupby(regime_col):
        returns = g[return_col].dropna()
        if len(returns) == 0:
            # Si no hay datos de retorno, marcamos NaN
            mean_ret = np.nan
            vol_ret = np.nan
            median_ret = np.nan
            max_dd = np.nan
        else:
            cum_curve = (1 + returns).cumprod()
            peak = cum_curve.cummax()
            drawdown = cum_curve / peak - 1.0
            max_dd = drawdown.min()

            mean_ret = returns.mean()
            vol_ret = returns.std()
            median_ret = returns.median()

        stats = RegimeStats(
            regime=int(regime),
            count=len(g),
            freq=len(g) / total_count if total_count > 0 else 0.0,
            mean_return=mean_ret,
            vol_return=vol_ret,
            median_return=median_ret,
            max_drawdown=max_dd,
        )
        results.append(stats)

    # Ordenamos por régimen para consistencia
    results.sort(key=lambda x: x.regime)
    return results


def compute_transition_matrix(
    df: pd.DataFrame,
    regime_col: str = "regime",
    date_col: str = "date",
) -> pd.DataFrame:
    """
    Calcula la matriz de transición empírica entre regímenes.

    Args:
        df: DataFrame con columnas de régimen y fecha.
        regime_col: nombre de la columna de régimen.
        date_col: columna de fecha para ordenar.

    Returns:
        DataFrame de matriz de transición (origen x destino).
    """
    if regime_col not in df.columns:
        raise KeyError(f"Columna de régimen '{regime_col}' no encontrada.")
    if date_col not in df.columns:
        raise KeyError(f"Columna de fecha '{date_col}' no encontrada.")

    df_sorted = df.sort_values(date_col).reset_index(drop=True)
    regimes = df_sorted[regime_col].values
    unique_regimes = np.sort(df_sorted[regime_col].unique())

    n = len(unique_regimes)
    idx_map = {reg: i for i, reg in enumerate(unique_regimes)}
    counts = np.zeros((n, n), dtype=float)

    for i in range(len(regimes) - 1):
        r_from = regimes[i]
        r_to = regimes[i + 1]
        counts[idx_map[r_from], idx_map[r_to]] += 1

    # Normalizamos filas
    with np.errstate(divide="ignore", invalid="ignore"):
        row_sums = counts.sum(axis=1, keepdims=True)
        probs = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0)

    transition_df = pd.DataFrame(
        probs,
        index=[f"from_{r}" for r in unique_regimes],
        columns=[f"to_{r}" for r in unique_regimes],
    )
    return transition_df


def summarize_current_regime(
    df: pd.DataFrame,
    regime_stats: List[RegimeStats],
    date_col: str = "date",
    regime_col: str = "regime",
    regime_prob_col: str = "regime_prob",
) -> CurrentRegimeSummary:
    """
    Construye un resumen del régimen actual (última fila del dataset).

    Args:
        df: DataFrame con datos históricos.
        regime_stats: lista de stats por régimen.
        date_col: nombre de la columna de fecha.
        regime_col: nombre de la columna de régimen.
        regime_prob_col: columna con probabilidad del régimen actual.

    Returns:
        CurrentRegimeSummary.
    """
    df_sorted = df.sort_values(date_col).reset_index(drop=True)
    last_row = df_sorted.iloc[-1]

    current_regime = int(last_row[regime_col])
    current_prob = float(last_row.get(regime_prob_col, np.nan))
    current_date = pd.to_datetime(last_row[date_col])

    # Buscamos stats históricas para este régimen
    stats_map: Dict[int, RegimeStats] = {s.regime: s for s in regime_stats}
    s = stats_map.get(current_regime)

    if s is None:
        # Algo raro: no tenemos stats para el régimen actual
        mean_ret = np.nan
        vol_ret = np.nan
        freq = 0.0
    else:
        mean_ret = s.mean_return
        vol_ret = s.vol_return
        freq = s.freq

    # Comentario básico
    if np.isnan(mean_ret):
        comment = "No hay suficientes datos históricos para este régimen."
    elif mean_ret > 0 and vol_ret < df_sorted[regime_col].count():
        # Esto es medio arbitrario, se puede tunear
        comment = "Históricamente este régimen se asocia con retornos positivos."
    elif mean_ret > 0:
        comment = "Régimen históricamente positivo, aunque con volatilidad relevante."
    else:
        comment = "Régimen históricamente más bien defensivo/negativo."

    return CurrentRegimeSummary(
        date=current_date,
        regime=current_regime,
        regime_prob=current_prob,
        mean_return=mean_ret,
        vol_return=vol_ret,
        historical_freq=freq,
        comment=comment,
    )


# -------------------------------------------------------------------------
# Generación de reporte en markdown
# -------------------------------------------------------------------------


def format_percentage(x: float, decimals: int = 1) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x * 100:.{decimals}f}%"


def format_return(x: float, decimals: int = 2) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x * 100:.{decimals}f}%"


def generate_markdown_report(
    current: CurrentRegimeSummary,
    regime_stats: List[RegimeStats],
    transition_matrix: pd.DataFrame,
    title: str = "Reporte de Regímenes Macro Semanales",
) -> str:
    """
    Genera un string de texto en formato markdown con el reporte completo.

    Args:
        current: resumen del régimen actual.
        regime_stats: lista de stats por régimen.
        transition_matrix: DataFrame con la matriz de transición.
        title: título del reporte.

    Returns:
        String de markdown.
    """
    lines: List[str] = []
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"Fecha del último dato: **{current.date.date()}**")
    lines.append("")
    lines.append("## Régimen actual")
    lines.append("")
    lines.append(f"- Régimen: **{current.regime}**")
    lines.append(f"- Probabilidad asignada: **{format_percentage(current.regime_prob, 1)}**")
    lines.append(f"- Retorno semanal medio histórico: **{format_return(current.mean_return)}**")
    lines.append(f"- Volatilidad semanal histórica (desvío estándar): "
                 f"**{format_return(current.vol_return)}**")
    lines.append(f"- Frecuencia histórica de este régimen: "
                 f"**{format_percentage(current.historical_freq, 1)}**")
    lines.append(f"- Comentario: {current.comment}")
    lines.append("")

    # Tabla de stats por régimen
    lines.append("## Estadísticas por régimen")
    lines.append("")
    lines.append("| Régimen | Observaciones | Frec. histórica | Retorno medio | Volatilidad | Mediana | Max Drawdown |")
    lines.append("|---------|---------------|-----------------|---------------|-------------|---------|--------------|")

    for s in regime_stats:
        lines.append(
            "| {reg} | {cnt} | {freq} | {mean} | {vol} | {med} | {dd} |".format(
                reg=s.regime,
                cnt=s.count,
                freq=format_percentage(s.freq, 1),
                mean=format_return(s.mean_return, 2),
                vol=format_return(s.vol_return, 2),
                med=format_return(s.median_return, 2),
                dd=format_return(s.max_drawdown, 2),
            )
        )

    lines.append("")

    # Matriz de transición
    lines.append("## Matriz de transición entre regímenes")
    lines.append("")
    # Header
    cols = list(transition_matrix.columns)
    header = "| Origen \\ Destino | " + " | ".join(cols) + " |"
    sep = "|-------------------|" + "|".join(["-------------" for _ in cols]) + "|"
    lines.append(header)
    lines.append(sep)

    for idx, row in transition_matrix.iterrows():
        row_vals = [format_percentage(v, 1) for v in row.values]
        line = f"| {idx} | " + " | ".join(row_vals) + " |"
        lines.append(line)

    lines.append("")
    return "\n".join(lines)


def save_markdown_report(text: str, path: str | Path) -> None:
    """
    Guarda el reporte markdown en disco.

    Args:
        text: contenido markdown.
        path: ruta de salida (.md).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    logger.info(f"Reporte guardado en: {path}")


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generar reporte de regímenes macro.")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Ruta al dataset con regímenes (parquet/csv).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=False,
        default=None,
        help="Ruta de salida para el reporte markdown. "
             "Si no se especifica, se imprime por stdout.",
    )
    parser.add_argument(
        "--date-col",
        type=str,
        default="date",
        help="Nombre de la columna de fecha.",
    )
    parser.add_argument(
        "--regime-col",
        type=str,
        default="regime",
        help="Nombre de la columna de régimen.",
    )
    parser.add_argument(
        "--regime-prob-col",
        type=str,
        default="regime_prob",
        help="Nombre de la columna de probabilidad del régimen.",
    )
    parser.add_argument(
        "--return-col",
        type=str,
        default="spx_ret_1w",
        help="Nombre de la columna de retorno semanal.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s - %(message)s",
    )

    args = parse_args()

    df = load_regime_data(args.input, date_col=args.date_col)
    regime_stats = compute_regime_stats(
        df,
        regime_col=args.regime_col,
        return_col=args.return_col,
    )
    transition_matrix = compute_transition_matrix(
        df,
        regime_col=args.regime_col,
        date_col=args.date_col,
    )
    current = summarize_current_regime(
        df,
        regime_stats=regime_stats,
        date_col=args.date_col,
        regime_col=args.regime_col,
        regime_prob_col=args.regime_prob_col,
    )

    md = generate_markdown_report(
        current=current,
        regime_stats=regime_stats,
        transition_matrix=transition_matrix,
    )

    if args.output:
        save_markdown_report(md, args.output)
    else:
        # Si no hay output, lo mandamos a stdout
        print(md)


if __name__ == "__main__":
    main()