"""
experiments/plot_comparison.py
-------------------------------
Thesis-quality Image 2:
RL Agent vs AODV — real NS-3 FlowMonitor metrics + live reward curve
Run: PYTHONPATH=/home/nitish/iomp/ns-3-dev python experiments/plot_comparison.py
"""

import os
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

RESULTS_DIR  = "results"
FLOW_RL      = os.path.join(RESULTS_DIR, "flow_stats_rl.csv")
FLOW_AODV    = os.path.join(RESULTS_DIR, "flow_stats_aodv.csv")
STEP_RL      = os.path.join(RESULTS_DIR, "sim_metrics_rl.csv")
STEP_AODV    = os.path.join(RESULTS_DIR, "sim_metrics_aodv.csv")
ENERGY_RL    = os.path.join(RESULTS_DIR, "energy_stats_rl.csv")
ENERGY_AODV  = os.path.join(RESULTS_DIR, "energy_stats_aodv.csv")
AGENT_LOG    = os.path.join(RESULTS_DIR, "rl_agent_log.csv")
OUTPUT_PNG   = os.path.join(RESULTS_DIR, "rl_vs_aodv_comparison.png")

# ── Thesis style ────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.linestyle":    "--",
    "grid.alpha":        0.35,
    "legend.framealpha": 0.9,
    "legend.fontsize":   10,
    "figure.dpi":        150,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
})

RL_COL   = "#1565C0"
AODV_COL = "#C62828"
EN_COL   = "#2E7D32"
FILL_A   = 0.10


# ── Helpers ─────────────────────────────────────────────────────────
def load_flow(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing {path} — run NS-3 simulation first.")
    df = pd.read_csv(path)
    print(f"[{label}] {len(df)} flows  ← {path}")
    return df


def load_csv_safe(path):
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        return df if not df.empty else None
    except Exception:
        return None


def summarise(df):
    tx   = df["tx_packets"].sum()
    rx   = df["rx_packets"].sum()
    lost = df["lost_packets"].sum()
    return {
        "tx":   tx, "rx": rx, "lost": lost,
        "loss": lost / tx if tx > 0 else 0.0,
        "delay": df["mean_delay_ms"].mean(),
        "tput":  df["throughput_kbps"].sum(),
    }


def summarise_energy(df):
    if df is None or df.empty:
        return {"consumed": 0.0, "remaining": 0.0, "per_node": 0.0}
    r = df.iloc[0]
    return {
        "consumed":  float(r["consumed_energy_j"]),
        "remaining": float(r["remaining_energy_j"]),
        "per_node":  float(r["energy_per_node_j"]),
    }


def pct(rl, aodv, lower_better=False):
    if aodv == 0: return 0.0
    return ((aodv - rl) / aodv * 100) if lower_better else ((rl - aodv) / aodv * 100)


def badge(ax, rl_val, aodv_val, lower_better=False):
    p = pct(rl_val, aodv_val, lower_better)
    color = "#1B5E20" if p >= 0 else "#B71C1C"
    ax.annotate(
        f"RL {'better' if p>=0 else 'worse'}: {'+' if p>=0 else ''}{p:.1f}%",
        xy=(0.97, 0.95), xycoords="axes fraction",
        ha="right", va="top", fontsize=9, color=color, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.85)
    )


def bar_pair(ax, rl_val, aodv_val, ylabel, title, lower_better=False):
    cats = ["RL Agent", "AODV"]
    vals = [rl_val, aodv_val]
    bars = ax.bar(cats, vals, color=[RL_COL, AODV_COL],
                  width=0.45, edgecolor="white", linewidth=0.8, zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2,
                v + max(vals)*0.02,
                f"{v:.2f}", ha="center", va="bottom",
                fontweight="bold", fontsize=11)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(vals) * 1.22)
    badge(ax, rl_val, aodv_val, lower_better)


# ── Build agent log from sim_metrics if rl_agent_log missing ────────
def build_reward_series():
    """Use sim_metrics_rl.csv to reconstruct reward per step."""
    df = load_csv_safe(AGENT_LOG)
    if df is not None and "reward" in df.columns and len(df) > 0:
        return df["step"].values, df["reward"].cumsum().values, "Live agent log"

    # Fallback: reconstruct from sim_metrics
    df = load_csv_safe(STEP_RL)
    if df is not None and len(df) > 0:
        rewards = df["packet_rate"] - df["delay"] - df["queue_length"]
        steps   = np.arange(1, len(rewards) + 1)
        return steps, rewards.cumsum().values, "Reconstructed from sim metrics"

    return None, None, None


# ── Main ─────────────────────────────────────────────────────────────
def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_rl   = load_flow(FLOW_RL,   "RL")
    df_aodv = load_flow(FLOW_AODV, "AODV")
    rl      = summarise(df_rl)
    aodv    = summarise(df_aodv)

    step_rl   = load_csv_safe(STEP_RL)
    step_aodv = load_csv_safe(STEP_AODV)
    en_rl     = summarise_energy(load_csv_safe(ENERGY_RL))
    en_aodv   = summarise_energy(load_csv_safe(ENERGY_AODV))
    en_saved  = en_aodv["consumed"] - en_rl["consumed"]

    steps, cumreward, reward_src = build_reward_series()

    # ── Summary table ──────────────────────────────────────────────
    print("\n" + "="*68)
    print(f"  {'METRIC':<30} {'RL AGENT':>13} {'AODV':>13} {'IMPROV':>8}")
    print("="*68)
    for name, rv, av, lb in [
        ("TX Packets",          rl["tx"],       aodv["tx"],       False),
        ("RX Packets",          rl["rx"],       aodv["rx"],       False),
        ("Lost Packets",        rl["lost"],     aodv["lost"],     True),
        ("Packet Loss Rate",    rl["loss"],     aodv["loss"],     True),
        ("Mean Delay (ms)",     rl["delay"],    aodv["delay"],    True),
        ("Throughput (Kbps)",   rl["tput"],     aodv["tput"],     False),
        ("Energy Consumed (J)", en_rl["consumed"], en_aodv["consumed"], True),
    ]:
        p = pct(rv, av, lb)
        print(f"  {name:<30} {rv:>13.4f} {av:>13.4f}  {'+' if p>=0 else ''}{p:.1f}%")
    print("="*68)

    # ── Figure: 3×2 grid, energy spans bottom row ──────────────────
    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(
        "RL-Based Dynamic Routing  vs  AODV Baseline\n"
        "NS-3 Simulation Results — 10 Nodes, 60 s, WiFi Ad-Hoc",
        fontsize=15, fontweight="bold", y=0.98
    )
    gs = gridspec.GridSpec(3, 2, figure=fig,
                           hspace=0.52, wspace=0.33,
                           height_ratios=[1, 1, 1])

    # Plot 1 — Delay over time
    ax1 = fig.add_subplot(gs[0, 0])
    if step_rl is not None:
        ax1.plot(step_rl["time"], step_rl["delay"],
                 color=RL_COL, lw=2, label="RL Agent")
    if step_aodv is not None:
        ax1.plot(step_aodv["time"], step_aodv["delay"],
                 color=AODV_COL, lw=2, ls="--", label="AODV")
    else:
        ax1.axhline(aodv["delay"] / 1000.0,
                    color=AODV_COL, lw=2, ls="--", label="AODV (avg)")
    ax1.set_title("End-to-End Delay over Simulation Time")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Delay (s)")
    ax1.legend()
    badge(ax1, rl["delay"], aodv["delay"], lower_better=True)

    # Plot 2 — Packet Loss
    ax2 = fig.add_subplot(gs[0, 1])
    bar_pair(ax2, rl["loss"]*100, aodv["loss"]*100,
             "Loss Rate (%)", "Packet Loss Rate", lower_better=True)

    # Plot 3 — Throughput
    ax3 = fig.add_subplot(gs[1, 0])
    bar_pair(ax3, rl["tput"], aodv["tput"],
             "Throughput (Kbps)", "Network Throughput", lower_better=False)

    # Plot 4 — Cumulative Reward
    ax4 = fig.add_subplot(gs[1, 1])
    if steps is not None:
        ax4.plot(steps, cumreward, color=RL_COL, lw=2, label="RL Agent")
        ax4.fill_between(steps, cumreward, alpha=FILL_A, color=RL_COL)
        ax4.axhline(0, color="#888888", lw=0.8, ls="--")
        ax4.set_xlabel("Simulation step")
        ax4.set_ylabel("Cumulative reward")
        ax4.set_title(f"Cumulative Reward (RL Agent)\n[{reward_src}]")
        ax4.legend(["RL Agent"])
        # Annotate final reward
        ax4.annotate(
            f"Final: {cumreward[-1]:.0f}",
            xy=(steps[-1], cumreward[-1]),
            xytext=(-40, 10), textcoords="offset points",
            fontsize=9, color=RL_COL, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=RL_COL, lw=1)
        )
    else:
        ax4.text(0.5, 0.5,
                 "Run run_rl_sim.py to\ngenerate agent log",
                 transform=ax4.transAxes,
                 ha="center", va="center", fontsize=11, color="gray")
        ax4.set_title("Cumulative Reward (RL Agent)")

    # Plot 5 — Energy (full bottom row)
    ax5 = fig.add_subplot(gs[2, :])
    x     = np.arange(2)
    w     = 0.28
    cats  = ["RL Agent", "AODV"]
    c_vals = [en_rl["consumed"],  en_aodv["consumed"]]
    r_vals = [en_rl["remaining"], en_aodv["remaining"]]

    b1 = ax5.bar(x - w/2, c_vals, w, color=[RL_COL, AODV_COL],
                 edgecolor="white", linewidth=0.8, label="Consumed (J)", zorder=3)
    b2 = ax5.bar(x + w/2, r_vals, w, color=[RL_COL, AODV_COL],
                 alpha=0.35, edgecolor="white", linewidth=0.8,
                 hatch="///", label="Remaining (J)", zorder=3)

    for b, v in zip(b1, c_vals):
        ax5.text(b.get_x()+b.get_width()/2, v + max(c_vals)*0.01,
                 f"{v:.2f} J", ha="center", va="bottom",
                 fontweight="bold", fontsize=11)
    for b, v in zip(b2, r_vals):
        ax5.text(b.get_x()+b.get_width()/2, v + max(r_vals)*0.01,
                 f"{v:.1f} J", ha="center", va="bottom",
                 fontsize=10, color="#555555")

    ax5.set_xticks(x)
    ax5.set_xticklabels(cats, fontsize=12)
    ax5.set_ylabel("Energy (Joules)")
    ax5.set_title("Energy Consumption — NS-3 BasicEnergySource Module")
    ax5.legend(loc="upper right")

    if en_saved > 0:
        ax5.annotate(
            f"RL saves {en_saved:.2f} J  "
            f"({en_saved/max(en_aodv['consumed'],1e-9)*100:.1f}% less than AODV)",
            xy=(0.5, 0.92), xycoords="axes fraction",
            ha="center", fontsize=12, fontweight="bold", color=EN_COL,
            bbox=dict(boxstyle="round,pad=0.4", fc="white",
                      ec=EN_COL, alpha=0.9)
        )

    plt.savefig(OUTPUT_PNG)
    print(f"\nSaved → {OUTPUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()
