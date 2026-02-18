def add_multi_horizon_targets(df, horizons=(1, 4, 12)):
    df = df.copy()
    df["regime_curr"] = df["regime_hmm_v4"].astype(int)

    for H in horizons:
        df[f"regime_next_{H}w"] = df["regime_curr"].shift(-H)
        df[f"change_next_{H}w"] = (
            df[f"regime_next_{H}w"] != df["regime_curr"]
        ).astype(int)

    return df.dropna()