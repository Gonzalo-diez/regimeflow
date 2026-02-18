import pandas as pd
from datetime import datetime
from pathlib import Path

OUTPUT_PATH = Path("outputs/macro_weekly_v4_with_cycle.parquet")

REGIME_LABELS = {
    1: "expansion_estable",
    2: "expansion_fuerte",
    4: "late_cycle_volatil",
    5: "desaceleracion",
    7: "fragilidad_pre_crisis",
    8: "recesion_stress",
}

def main():
    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"No encuentro {OUTPUT_PATH}. Primero corré:\n"
            f"  python -m src.pipeline.run_v4_hmm\n"
            f"  python scripts/add_cycle_phase_v4.py\n"
        )

    df = pd.read_parquet(OUTPUT_PATH)
    df = df.sort_values("date")

    last = df.iloc[-1]
    last_date = last["date"]
    last_regime = int(last["regime_hmm_v4"])
    last_phase = last["cycle_phase"]

    # Buscar nombre económico del régimen
    regime_name = REGIME_LABELS.get(last_regime, "desconocido")

    # Path reciente (últimas 5)
    recent_path = df.tail(5)[["date", "regime_hmm_v4"]]

    # Métricas de contexto
    ret_4w = last.get("ret_4w_sum", None)
    ret_12w = last.get("ret_12w_sum", None)
    vol_4w = last.get("vol_4w", None)
    vol_12w = last.get("vol_12w", None)

    # Construir reporte Markdown
    md = []
    md.append("# 📊 RegimeFlow v4 – Reporte de Régimen Actual\n")
    md.append(f"**Fecha última observación:** {last_date}")
    md.append(f"**Régimen HMM actual:** {last_regime} – *{regime_name}*")
    md.append(f"**Fase económica asignada:** **{last_phase}**\n")

    md.append("## 🔎 Contexto de mercado")
    md.append(f"- Retorno 4 semanas: **{ret_4w:.2%}**" if ret_4w is not None else "- Retorno 4 semanas: N/A")
    md.append(f"- Retorno 12 semanas: **{ret_12w:.2%}**" if ret_12w is not None else "- Retorno 12 semanas: N/A")
    md.append(f"- Volatilidad 4 semanas: **{vol_4w:.2%}**" if vol_4w is not None else "- Volatilidad 4 semanas: N/A")
    md.append(f"- Volatilidad 12 semanas: **{vol_12w:.2%}**" if vol_12w is not None else "- Volatilidad 12 semanas: N/A")

    md.append("\n## 🧭 Últimos 5 regímenes observados")
    for _, row in recent_path.iterrows():
        num = int(row["regime_hmm_v4"])
        name = REGIME_LABELS.get(num, "desconocido")
        md.append(f"- {row['date']} → {num} ({name})")

    # Guardar reporte
    OUTPUT_REPORT = Path("outputs/regime_report_latest.md")
    OUTPUT_REPORT.write_text("\n".join(md), encoding="utf-8")

    print(f"✅ Reporte generado en: {OUTPUT_REPORT}")
    print(f"Régimen actual: {last_regime} – {regime_name}")
    print(f"Fase económica: {last_phase}")

if __name__ == "__main__":
    main()
import pandas as pd
from datetime import datetime
from pathlib import Path

OUTPUT_PATH = Path("outputs/macro_weekly_v4_with_cycle.parquet")

REGIME_LABELS = {
    0: "transición / rango",
    1: "expansion_estable",
    2: "expansion_fuerte",
    4: "late_cycle_volatil",
    5: "desaceleracion",
    7: "fragilidad_pre_crisis",
    8: "recesion_stress",
}

def main():
    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(
            f"No encuentro {OUTPUT_PATH}. Primero corré:\n"
            f"  python -m src.pipeline.run_v4_hmm\n"
            f"  python scripts/add_cycle_phase_v4.py\n"
        )

    df = pd.read_parquet(OUTPUT_PATH)
    df = df.sort_values("date")

    last = df.iloc[-1]
    last_date = last["date"]
    last_regime = int(last["regime_hmm_v4"])
    last_phase = last["cycle_phase"]

    # Buscar nombre económico del régimen
    regime_name = REGIME_LABELS.get(last_regime, "desconocido")

    # Path reciente (últimas 5)
    recent_path = df.tail(5)[["date", "regime_hmm_v4"]]

    # Métricas de contexto
    ret_4w = last.get("ret_4w_sum", None)
    ret_12w = last.get("ret_12w_sum", None)
    vol_4w = last.get("vol_4w", None)
    vol_12w = last.get("vol_12w", None)

    # Construir reporte Markdown
    md = []
    md.append("# 📊 RegimeFlow v4 – Reporte de Régimen Actual\n")
    md.append(f"**Fecha última observación:** {last_date}")
    md.append(f"**Régimen HMM actual:** {last_regime} – *{regime_name}*")
    md.append(f"**Fase económica asignada:** **{last_phase}**\n")

    md.append("## 🔎 Contexto de mercado")
    md.append(f"- Retorno 4 semanas: **{ret_4w:.2%}**" if ret_4w is not None else "- Retorno 4 semanas: N/A")
    md.append(f"- Retorno 12 semanas: **{ret_12w:.2%}**" if ret_12w is not None else "- Retorno 12 semanas: N/A")
    md.append(f"- Volatilidad 4 semanas: **{vol_4w:.2%}**" if vol_4w is not None else "- Volatilidad 4 semanas: N/A")
    md.append(f"- Volatilidad 12 semanas: **{vol_12w:.2%}**" if vol_12w is not None else "- Volatilidad 12 semanas: N/A")

    md.append("\n## 🧭 Últimos 5 regímenes observados")
    for _, row in recent_path.iterrows():
        num = int(row["regime_hmm_v4"])
        name = REGIME_LABELS.get(num, "desconocido")
        md.append(f"- {row['date']} → {num} ({name})")

    # Guardar reporte
    OUTPUT_REPORT = Path("outputs/regime_report_latest.md")
    OUTPUT_REPORT.write_text("\n".join(md), encoding="utf-8")

    print(f"✅ Reporte generado en: {OUTPUT_REPORT}")
    print(f"Régimen actual: {last_regime} – {regime_name}")
    print(f"Fase económica: {last_phase}")

if __name__ == "__main__":
    main()