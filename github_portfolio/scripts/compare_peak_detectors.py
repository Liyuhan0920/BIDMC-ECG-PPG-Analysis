from pathlib import Path

import numpy as np
import pandas as pd
import neurokit2 as nk

import bidmc_pipeline as bp

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "results/tables"

files = bp.paths(ROOT / "data")

df = pd.read_csv(
    TABLE / "02_window_features.csv",
    dtype={"record": str}
)

df["record"] = df["record"].str.zfill(2)
df["E3"] = np.nan
df["E3_status"] = "not_processed"

for rid, group in df.groupby("record"):

    signals = bp.read_csv(files[rid][0])

    for idx, row in group.iterrows():

        start = (int(row.window) - 1) * bp.WIN

        raw, _, status = bp.wave_window(
            signals, "PLETH", start
        )

        if raw is None:
            df.loc[idx, "E3_status"] = status
            continue

        clean = bp.filt(raw, 0.5, 8)

        try:
            _, info = nk.ppg_peaks(
                clean,
                sampling_rate=bp.FS,
                method="elgendi",
                correct_artifacts=False
            )

            peaks = np.asarray(
                info["PPG_Peaks"],
                dtype=int
            )

            value = bp.rate(peaks)

            df.loc[idx, "E3"] = value

            df.loc[idx, "E3_status"] = (
                "ok" if np.isfinite(value)
                else "invalid_rate"
            )

        except Exception as e:
            df.loc[idx, "E3_status"] = (
                f"error:{type(e).__name__}"
            )

    print(f"{rid}: completed")

df.to_csv(
    TABLE / "12_peak_detector_features.csv",
    index=False
)

rows = []
agreements = []

for split in ["dev", "test"]:

    sub = df[df.split == split]

    for ref in ["ref_hr", "ref_pulse"]:

        common = sub.dropna(
            subset=["E1", "E3", ref]
        )

        populations = [
            ("all_eligible", sub),
            ("common_E1_E3", common)
        ]

        for population, data in populations:

            for method in ["E1", "E3"]:

                result = bp.window_metrics(
                    data, method, ref
                )

                rows.append({
                    "split": split,
                    "population": population,
                    "method": method,
                    "reference": ref,
                    **result
                })

        for method in ["E1", "E3"]:

            if len(common) == 0:
                continue

            result, _ = bp.record_agreement(
                common, method, ref,
                bootstrap=2000
            )

            agreements.append({
                "split": split,
                "method": method,
                "reference": ref,
                "population": "common_E1_E3",
                **result
            })

metrics = pd.DataFrame(rows)

metrics.to_csv(
    TABLE / "13_peak_detector_metrics.csv",
    index=False
)

pd.DataFrame(agreements).to_csv(
    TABLE / "14_peak_detector_agreement.csv",
    index=False
)

print("\n========== PEAK DETECTOR COMPARISON ==========")

cols = [
    "split", "population", "reference", "method",
    "paired_windows", "mae", "rmse",
    "bias_window", "within_5bpm",
    "output_coverage"
]

print(
    metrics[cols].round(4).to_string(index=False)
)

print("\nALL DONE")
