from pathlib import Path

import numpy as np
import pandas as pd
import bidmc_pipeline as bp

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/tables"

files = bp.paths(ROOT / "data")

df = pd.read_csv(
    TABLE / "12_peak_detector_features.csv",
    dtype={"record": str}
)

df["record"] = df["record"].str.zfill(2)

df["max_flat_duration"] = np.nan
df["flat_fraction"] = np.nan
df["E4"] = np.nan
df["E4_status"] = "not_processed"

FLAT_THRESHOLD = 0.2


def flat_features(x):

    flat = np.abs(np.diff(x)) <= 1e-10

    edges = np.flatnonzero(
        np.diff(
            np.r_[False, flat, False]
            .astype(int)
        )
    )

    lengths = edges[1::2] - edges[::2]

    max_duration = (
        lengths.max() / bp.FS
        if len(lengths) else 0.0
    )

    return max_duration, flat.mean()


for rid, group in df.groupby("record"):

    signals = bp.read_csv(files[rid][0])

    for idx, row in group.iterrows():

        start = (int(row.window) - 1) * bp.WIN

        # 直接检查原始波形
        # 避免滤波掩盖平直或截幅现象
        t = signals["TIME [S]"].to_numpy()

        mask = (
            (t >= start)
            & (t < start + bp.WIN)
        )

        raw = signals.loc[
            mask, "PLETH"
        ].to_numpy(dtype=float)

        if (
            len(raw) != bp.FS * bp.WIN
            or not np.isfinite(raw).all()
        ):
            df.loc[idx, "E4_status"] = "invalid_raw"
            continue

        duration, fraction = flat_features(raw)

        df.loc[idx, "max_flat_duration"] = duration
        df.loc[idx, "flat_fraction"] = fraction

        if not np.isfinite(row.E3):

            status = "invalid_E3"

        elif duration > FLAT_THRESHOLD:

            status = "rejected_flatline"

        else:

            df.loc[idx, "E4"] = row.E3
            status = "accepted"

        df.loc[idx, "E4_status"] = status

    print(f"{rid}: completed")

df.to_csv(
    TABLE / "15_signal_quality_features.csv",
    index=False
)

rows = []
agreements = []

for split in ["dev", "test"]:

    sub = df[df.split == split].copy()

    for ref in ["ref_hr", "ref_pulse"]:

        for method in ["E3", "E4"]:

            rows.append({
                "split": split,
                "reference": ref,
                "method": method,
                **bp.window_metrics(
                    sub, method, ref
                )
            })

        # 各方案各自有效记录的一致性分析
        for method in ["E3", "E4"]:

            result, _ = bp.record_agreement(
                sub, method, ref,
                bootstrap=2000
            )

            agreements.append({
                "split": split,
                "reference": ref,
                "method": method,
                **result
            })

metrics = pd.DataFrame(rows)

metrics.to_csv(
    TABLE / "16_signal_quality_metrics.csv",
    index=False
)

pd.DataFrame(agreements).to_csv(
    TABLE / "17_signal_quality_agreement.csv",
    index=False
)

print("\n========== QUALITY CONTROL ==========")

print(
    df.groupby(["split", "E4_status"])
    .size().to_string()
)

print("\n========== E3 vs E4 ==========")

cols = [
    "split", "reference", "method",
    "paired_windows", "mae", "rmse",
    "bias_window", "within_5bpm",
    "output_coverage", "joint_success_le5"
]

print(
    metrics[cols].round(4)
    .to_string(index=False)
)

print("\n========== RECORD 40 ==========")

print(
    df.loc[df.record == "40", [
        "record", "window",
        "ref_hr", "ref_pulse",
        "E3", "E4",
        "max_flat_duration",
        "E4_status"
    ]].round(4).to_string(index=False)
)

print("\nALL DONE")
