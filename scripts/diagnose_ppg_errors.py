from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import bidmc_pipeline as bp

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/error_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)

files = bp.paths(ROOT / "data")

features = pd.read_csv(
    ROOT / "results/tables/02_window_features.csv",
    dtype={"record": str}
)

features["record"] = features["record"].str.zfill(2)

targets = {
    "40": list(range(1, 9)),
    "41": [2, 3, 4, 7],
    "35": [1, 4, 6]
}

for rid, windows in targets.items():

    signals = bp.read_csv(files[rid][0])

    for w in windows:

        start = (w - 1) * bp.WIN

        raw, _, _ = bp.wave_window(
            signals, "PLETH", start
        )

        ecg, _, _ = bp.wave_window(
            signals, "II", start
        )

        if raw is None or ecg is None:
            continue

        clean = bp.filt(raw, 0.5, 8)
        ec = bp.filt(ecg, 0.5, 40)

        pp = bp.ppg_peaks(clean)
        ep = bp.ecg_peaks(ec, "neurokit")

        t = np.arange(len(raw)) / bp.FS

        row = features[
            (features.record == rid)
            & (features.window == w)
        ].iloc[0]

        for duration in [15, 60]:

            fig, axes = plt.subplots(
                3, 1, figsize=(14, 8),
                sharex=True
            )

            axes[0].plot(t, raw, lw=0.9)
            axes[0].set_ylabel("Raw PPG")

            axes[1].plot(t, clean, lw=0.9)
            axes[1].scatter(
                t[pp], clean[pp],
                s=14, color="red"
            )
            axes[1].set_ylabel("Filtered PPG")

            axes[2].plot(t, ec, lw=0.9)
            axes[2].scatter(
                t[ep], ec[ep],
                s=14, color="red"
            )
            axes[2].set_ylabel("ECG")
            axes[2].set_xlabel("Time (s)")

            axes[2].set_xlim(0, duration)

            fig.suptitle(
                f"Record {rid}, Window {w}\n"
                f"HR={row.ref_hr:.2f}, "
                f"PULSE={row.ref_pulse:.2f}, "
                f"E1={row.E1:.2f}, "
                f"SQI={row.PPG_SQI:.3f}"
            )

            fig.tight_layout()

            fig.savefig(
                OUT / f"{rid}_w{w}_{duration}s.png",
                dpi=200
            )

            plt.close(fig)

        print(
            f"Record {rid}, Window {w}: "
            f"PPG peaks={len(pp)}, "
            f"ECG peaks={len(ep)}, "
            f"PR={bp.rate(pp):.2f}, "
            f"HR={bp.rate(ep):.2f}"
        )

print("DIAGNOSIS COMPLETE")
