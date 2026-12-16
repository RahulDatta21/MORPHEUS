"""Average the bandit simulations over seeds (results/bandit_simulation_seed*.csv).

    python scripts/summarize_bandit.py
-> results/bandit_simulation_summary.csv, figures/bandit_simulation_seeds.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.road_network import PROJECT_ROOT, load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    res = PROJECT_ROOT / cfg["paths"]["results_dir"]
    files = sorted(res.glob("bandit_simulation_seed*.csv"))
    if not files:
        sys.exit("no results/bandit_simulation_seed*.csv; run scripts/green_bandit.py simulate --tag seedN")
    df = pd.concat([pd.read_csv(f).assign(seed=f.stem.split("seed")[-1]) for f in files])
    cols = ["weight_error", "regret_km", "alpha_hat", "beta_hat", "gamma_hat", "questions_answered"]
    summ = df.groupby(["strategy", "round"])[cols].agg(["mean", "std"]).round(3)
    summ.to_csv(res / "bandit_simulation_summary.csv")
    pd.set_option("display.width", 200)
    print(f"{len(files)} seeds: {[f.stem for f in files]}")
    print(summ.xs("mean", axis=1, level=1).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for strat, g in df.groupby("strategy"):
        m = g.groupby("round")[["weight_error", "regret_km"]].agg(["mean", "std"])
        for ax, c in zip(axes, ["weight_error", "regret_km"]):
            ax.plot(m.index, m[(c, "mean")], marker="o", label=strat)
            ax.fill_between(m.index, m[(c, "mean")] - m[(c, "std")],
                            m[(c, "mean")] + m[(c, "std")], alpha=0.15)
    axes[0].set(xlabel="trips", ylabel="|learned - true weights|", title="Weight error (mean ± sd)")
    axes[1].set(xlabel="trips", ylabel="extra cost vs best route (km-equiv.)", title="Regret on held-out trips")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Feedback loop with a synthetic user, {len(files)} seeds", fontsize=10)
    fig.tight_layout()
    out = PROJECT_ROOT / cfg["paths"]["figures_dir"] / "bandit_simulation_seeds.png"
    fig.savefig(out, dpi=130)
    print(f"saved results/bandit_simulation_summary.csv, {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
