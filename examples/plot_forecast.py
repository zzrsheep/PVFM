"""Plot the bundled example's historical power and predicted quantiles."""

import argparse
import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

EXAMPLE = Path(__file__).resolve().parent / "bannerton"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    site = json.loads((EXAMPLE / "site.json").read_text())
    history = pd.read_csv(EXAMPLE / "history.csv", parse_dates=["datetime"])
    observed = pd.read_csv(EXAMPLE / "observed.csv", parse_dates=["datetime"])
    forecast = pd.read_csv(args.forecast, parse_dates=["datetime"])
    if not forecast.datetime.equals(
        pd.read_csv(EXAMPLE / "future.csv", parse_dates=["datetime"]).datetime
    ):
        raise ValueError("Forecast timestamps must match the bundled example")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "pvfm-example",
        }
    )
    fig, ax = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    ax.set_title("Bannerton Solar Park | 24-hour forecast", loc="left", weight="bold")
    ax.plot(
        history.datetime,
        history.power / site["capacity"],
        color="#444444",
        lw=1.4,
        label="Observed history",
    )
    ax.fill_between(
        forecast.datetime, forecast.q05, forecast.q95,
        color="#b7cfe8", label="Q05–Q95",
    )
    ax.fill_between(
        forecast.datetime, forecast.q10, forecast.q90,
        color="#81acd5", label="Q10–Q90",
    )
    ax.plot(forecast.datetime, forecast.q50, color="#185589", lw=1.8, label="Q50")
    ax.plot(
        observed.datetime, observed.power / site["capacity"],
        color="#444444", lw=1.2, ls=":", marker="o", ms=2.5,
        label="Observed future",
    )
    ax.axvline(forecast.datetime.iloc[0], color="#888888", ls="--", lw=0.9)
    ax.set_ylabel("Capacity factor")
    ax.set_xlabel("Local time (UTC+10)")
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.grid(axis="y", alpha=0.2, linewidth=0.6)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.set_ylim(-0.06, 0.95)
    ax.margins(x=0.02, y=0.12)
    if args.output.suffix.lower() == ".svg":
        fig.savefig(args.output, metadata={"Date": None})
    else:
        fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
