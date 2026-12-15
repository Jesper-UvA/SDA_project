from pathlib import Path
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
matplotlib.use("Agg")

BGE_M3_SECONDS = 375.0  # 6m 15s

plt.rcParams.update({
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def plot_similarity_comparison(
    baseline_csv: str = "baseline_results_N3.csv",
    paraphrase_n3_csv: str = "plagiarism_results_N3.csv",
    semantic_csv: str = "semantic_similarities.csv",
) -> None:
    base_df = pd.read_csv(baseline_csv)
    para_df = pd.read_csv(paraphrase_n3_csv)
    sem_df = pd.read_csv(semantic_csv)

    b_vals = pd.to_numeric(base_df["Sim_N3"], errors="coerce").dropna().values
    p_vals = pd.to_numeric(para_df["Sim_N3"], errors="coerce").dropna().values
    s_vals = pd.to_numeric(sem_df["Semantic_Similarity"], errors="coerce").dropna().values

    merged = pd.merge(
        para_df[["ID", "Sim_N3"]],
        sem_df[["ID", "Semantic_Similarity"]],
        on="ID",
    ).dropna()

    _, u_p = stats.mannwhitneyu(p_vals, b_vals, alternative="two-sided")
    _, w_p = stats.wilcoxon(merged["Semantic_Similarity"], merged["Sim_N3"])
    r_p, _ = stats.pearsonr(merged["Sim_N3"], merged["Semantic_Similarity"])

    # Slide 7: Distributions + Paired Scatter
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    bp = ax1.boxplot(
        [b_vals, p_vals, s_vals],
        labels=[
            f"Baseline N=3\n(n={len(b_vals):,})",
            f"Paraphrase N=3\n(n={len(p_vals):,})",
            f"Paraphrase BGE-M3\n(n={len(s_vals):,})",
        ],
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="#111111", linewidth=2),
    )
    for box, c in zip(bp["boxes"], ["#90A4AE", "#1E88E5", "#00897B"]):
        box.set_facecolor(c)
        box.set_alpha(0.78)

    means = [b_vals.mean(), p_vals.mean(), s_vals.mean()]
    ax1.scatter([1, 2, 3], means, color="#D81B60", zorder=5, s=45, label="Mean")
    for i, m in enumerate(means, start=1):
        ax1.text(i, m + 0.03, f"{m:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    sig_txt = (
        f"Para vs Base (N=3): p {'< 0.001' if u_p < 0.001 else f'= {u_p:.3f}'}\n"
        f"Paired BGE-M3 vs N=3: p {'< 0.001' if w_p < 0.001 else f'= {w_p:.3f}'}"
    )
    ax1.text(
        0.03, 0.96, sig_txt, transform=ax1.transAxes, fontsize=8.2, va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9FA", edgecolor="#DDDDDD"),
    )

    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Similarity Score")
    ax1.set_title("Similarity Distributions Across Conditions", fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.5)

    hb = ax2.hexbin(
        merged["Sim_N3"],
        merged["Semantic_Similarity"],
        gridsize=35,
        cmap="Blues",
        mincnt=1,
        bins="log",
    )
    ax2.plot([0, 1], [0, 1], "--", color="#D81B60", linewidth=1.2, label="y = x")
    reworded = merged[(merged["Sim_N3"] < 0.5) & (merged["Semantic_Similarity"] > 0.75)]
    ax2.scatter(
        reworded["Sim_N3"],
        reworded["Semantic_Similarity"],
        color="#FF6F00",
        s=10,
        alpha=0.65,
        label=f"Low N=3 (<0.5) & High Sem (>0.75): n={len(reworded)}",
    )
    plt.colorbar(hb, ax=ax2, pad=0.02, label="Pair Count (log)")

    mean_diff = (merged["Semantic_Similarity"] - merged["Sim_N3"]).mean()
    ax2.text(
        0.04, 0.95,
        f"n = {len(merged):,} pairs\nPearson r = {r_p:.3f}\nMean diff = +{mean_diff:.3f}",
        fontsize=8.2, va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    )
    ax2.set_xlabel("Character 3-Gram Cosine (Sim_N3)")
    ax2.set_ylabel("BGE-M3 Semantic Similarity")
    ax2.set_title(f"Paired Paraphrase Scores (n={len(merged):,})", fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig("slide7_distributions_and_scatter.png")
    plt.close(fig)

    # Slide 8: Threshold Sensitivity ("Missed" Paraphrases)
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    thresholds = [0.50, 0.60, 0.70]
    n3_pct = [(merged["Sim_N3"] < t).mean() * 100 for t in thresholds]
    sem_pct = [(merged["Semantic_Similarity"] < t).mean() * 100 for t in thresholds]

    x = np.arange(len(thresholds))
    w = 0.34
    b1 = ax.bar(x - w / 2, n3_pct, w, label="3-Gram Cosine (Sim_N3)", color="#1E88E5")
    b2 = ax.bar(x + w / 2, sem_pct, w, label="BGE-M3 Semantic", color="#00897B")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.35,
                f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"< {t:.2f}" for t in thresholds])
    ax.set_xlabel("Similarity Cutoff (Below = Low / Missed Paraphrase)")
    ax.set_ylabel("Share of Paraphrase Pairs (%)")
    ax.set_ylim(0, max(n3_pct) + 3.2)
    ax.set_title("Paraphrase Pairs Below Cutoff by Method (n = 7,442)", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend()

    fig.tight_layout()
    fig.savefig("slide8_threshold_misses.png")
    plt.close(fig)


def plot_multi_n_and_runtime(
    multi_n_csv: str | None = None,
    n_cols: list[str] | None = None,
    runtime_labels: list[str] | None = None,
    runtime_seconds: list[float] | None = None,
) -> None:
    fig, (ax_n, ax_t) = plt.subplots(1, 2, figsize=(12.8, 4.6))

    if multi_n_csv and n_cols and Path(multi_n_csv).exists():
        multi_n = pd.read_csv(multi_n_csv)
        n_means = [pd.to_numeric(multi_n[col], errors="coerce").mean() for col in n_cols]
        n_stds = [pd.to_numeric(multi_n[col], errors="coerce").std() for col in n_cols]
        bars = ax_n.bar(n_cols, n_means, yerr=n_stds, capsize=4, color="#3949AB", alpha=0.88)
        for bar, m in zip(bars, n_means):
            ax_n.text(
                bar.get_x() + bar.get_width() / 2, m + 0.03,
                f"{m:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
            )
        ax_n.set_ylim(0, 1.15)
        ax_n.set_ylabel("Mean Cosine Similarity (±1 SD)")
        ax_n.set_xlabel("Character N-Gram Size")
        ax_n.set_title("Paraphrase Similarity by N-Gram Size", fontweight="bold")
        ax_n.grid(axis="y", linestyle=":", alpha=0.5)
    else:
        ax_n.text(
            0.5, 0.5,
            "Run cosine_sim.py with N = 2,3,4,5\nto generate plagiarism_results_N_2_3_4_5.csv\nfor Subquestion 2",
            ha="center", va="center", fontsize=9.5, color="#333333",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F4F6F9", edgecolor="#CCCCCC"),
        )
        ax_n.set_xticks([])
        ax_n.set_yticks([])
        ax_n.set_title("N-Gram Size Effect (Pending Multi-N Run)", fontweight="bold")

    labels = runtime_labels or [
        "3-Gram Baseline\n(~11s)",
        "3-Gram Paraphrase\n(~13)",
        "BGE-M3 Semantic\n(6m 15s)",
    ]
    secs = runtime_seconds or [11.0, 13.5, BGE_M3_SECONDS]
    colors = ["#5C6BC0", "#1E88E5", "#00897B"][: len(secs)]

    bars = ax_t.barh(labels, secs, color=colors, height=0.45)
    ax_t.set_xlim(0, max(secs) * 1.18)
    for bar, s in zip(bars, secs):
        ax_t.text(
            s + max(secs) * 0.02, bar.get_y() + bar.get_height() / 2,
            f"{s:.0f}s", va="center", fontsize=9.5, fontweight="bold",
        )
    ax_t.set_xlabel("Execution Time (seconds)")
    ax_t.set_title("Runtime Comparison Across Methods", fontweight="bold")
    ax_t.grid(axis="x", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig("slide9_ngram_and_runtime.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_similarity_comparison()
    plot_multi_n_and_runtime(
        multi_n_csv="plagiarism_results_N_2_3_4_5.csv",
        n_cols=["Sim_N2", "Sim_N3", "Sim_N4", "Sim_N5"],
    )
    print("Generated slide plots.")
