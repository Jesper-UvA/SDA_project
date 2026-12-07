import math
import os
from collections import Counter

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

data_dir = "Webis-CPC-11"

# Collect all original files
orig_files = []
for root, _, files in os.walk(data_dir):
    for filename in files:
        if filename.endswith("-original.txt"):
            orig_files.append(os.path.join(root, filename))

# Sort the files
orig_files.sort(key=lambda p: int(os.path.basename(p).split("-")[0]))

rows = []
for orig_path in orig_files:
    pair_id = int(os.path.basename(orig_path).split("-")[0])
    base = orig_path[: -len("-original.txt")]
    para_path = base + "-paraphrase.txt"

    rows.append({
        "ID": pair_id,
        "Original_Path": orig_path,
        "Paraphrased_Path": para_path,
        "Original_File": os.path.basename(orig_path),
        "Paraphrased_File": os.path.basename(para_path),
    })

df = pd.DataFrame(rows)

print(f"Loaded {len(df)} pairs (IDs 1 to {df['ID'].max()}).")

mode = input("Enter mode ('baseline' or 'plagiarism'): ").strip().lower()

if mode not in {"baseline", "plagiarism"}:
    raise SystemExit("Invalid mode. Please enter 'baseline' or 'plagiarism'.")

choice = input("Enter ID (e.g. 50),"
               " range (e.g. 1010-1030), or 'all': ").strip().lower()

if choice == "all":
    subset = df.copy()
elif "-" in choice:
    start, end = map(int, choice.split("-"))
    subset = df[(df["ID"] >= start) & (df["ID"] <= end)].copy()
else:
    target = int(choice)
    subset = df[df["ID"] == target].copy()

n_input = input("Enter n-gram size(s) (e.g. 3 or 2,3,4,5): ").strip()

n_values = []
for part in n_input.split(","):
    part = part.strip()
    if not part:
        continue
    val = int(part)
    if val < 2:
        raise SystemExit("N-gram size must be >= 2.")
    if val not in n_values:
        n_values.append(val)

if not n_values:
    raise SystemExit("Please enter at least ]"
                     "one valid n-gram size (e.g. 3 or 2,3,4,5).")


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip().lower()


def char_ngrams(text: str, n: int, pad_char: str = "$") -> Counter:
    """Count the character n-grams of a text.

    The text is padded with n-1 pad characters on both sides (same as the
    ngram library), so the first and last characters also get full n-grams.
    """
    padded = pad_char * (n - 1) + text + pad_char * (n - 1)
    return Counter(padded[i:i + n] for i in range(len(padded) - n + 1))


def cosine_similarity(text_a: str, text_b: str, n: int) -> float:
    """Cosine similarity between the n-gram count vectors of two texts.

    cos(A, B) = (A . B) / (||A|| * ||B||)
    """
    vec_a = char_ngrams(text_a, n)
    vec_b = char_ngrams(text_b, n)

    dot = sum(count * vec_b[gram] for gram, count in vec_a.items())
    norm_a = math.sqrt(sum(c * c for c in vec_a.values()))
    norm_b = math.sqrt(sum(c * c for c in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# Build lookup for baseline comparisons (unrelated original files)
all_orig_paths = df["Original_Path"].tolist()
all_orig_names = df["Original_File"].tolist()
id_to_pos = {row_id: idx for idx, row_id in enumerate(df["ID"])}

# Pre-load texts for selected subset pairs
pair_records = []
for _, row in subset.iterrows():
    orig_text = read_text(row["Original_Path"])

    if mode == "plagiarism":
        target_path = row["Paraphrased_Path"]
        target_name = row["Paraphrased_File"]
    else:
        pos = id_to_pos[row["ID"]]
        next_pos = (pos + 1) % len(all_orig_paths)
        target_path = all_orig_paths[next_pos]
        target_name = all_orig_names[next_pos]

    target_text = read_text(target_path)
    pair_records.append({
        "ID": row["ID"],
        "Original_File": row["Original_File"],
        "Compared_With": target_name,
        "orig_text": orig_text,
        "target_text": target_text,
    })

if not pair_records:
    raise SystemExit("No matching rows to evaluate or plot.")

# Compute similarities for each requested n-gram size
scores_by_n = {}
for n in n_values:
    scores_by_n[n] = [
        round(cosine_similarity(rec["orig_text"], rec["target_text"], n), 4)
        for rec in pair_records
    ]

table_df = pd.DataFrame({
    "ID": [rec["ID"] for rec in pair_records],
    "Original_File": [rec["Original_File"] for rec in pair_records],
    "Compared_With": [rec["Compared_With"] for rec in pair_records],
})
for n in n_values:
    table_df[f"Sim_N{n}"] = scores_by_n[n]

print(f"\nMode: {mode} | Rows: {len(table_df)} | N values: {n_values}")
print(table_df.to_string(index=False))

print("\nSummary by N:")
summary_rows = []
for n in n_values:
    s = pd.Series(scores_by_n[n], dtype=float)
    summary_rows.append({
        "N": n,
        "Mean": round(float(s.mean()), 4),
        "Min": round(float(s.min()), 4),
        "Max": round(float(s.max()), 4),
    })
summary_df = pd.DataFrame(summary_rows)
print(summary_df.to_string(index=False))

best_row = summary_df.loc[summary_df["Mean"].idxmax()]
print(f"\nHighest mean similarity:"
      f" N={int(best_row['N'])} (mean={best_row['Mean']:.4f})")

# Plot results across one or multiple N values
if len(n_values) == 1:
    n = n_values[0]
    vals = scores_by_n[n]
    mean_score = float(pd.Series(vals, dtype=float).mean())
    ids = table_df["ID"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(ids, vals, color="#1b9e77", alpha=0.8, s=36)
    axes[0].axhline(mean_score, color="#333333",
                    linestyle="--", linewidth=1.2,
                    label=f"Mean ({mean_score:.3f})")
    axes[0].set_title(f"Cosine Similarity by ID"
                      f" (N={n}, {mode.capitalize()} Mode)")
    axes[0].set_xlabel("Document Pair ID")
    axes[0].set_ylabel(f"Cosine Similarity (N={n})")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend()

    axes[1].hist(vals, bins=20, color="#386cb0", edgecolor="white", alpha=0.85)
    axes[1].axvline(mean_score, color="#d95f02",
                    linestyle="--", linewidth=1.5,
                    label=f"Mean ({mean_score:.3f})")
    axes[1].set_title(f"Similarity Distribution "
                      f"(N={n}, {mode.capitalize()} Mode)")
    axes[1].set_xlabel(f"Cosine Similarity (N={n})")
    axes[1].set_ylabel("Number of Pairs")
    axes[1].set_xlim(0, 1.05)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    n_tag = f"N{n}"
else:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Mean similarity per N
    means = [
        float(pd.Series(scores_by_n[n], dtype=float).mean()) for n in n_values
    ]

    labels = [f"N={n}" for n in n_values]
    bars = axes[0].bar(labels, means, color="#386cb0",
                       edgecolor="white", alpha=0.9)
    for bar, m in zip(bars, means):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            m + 0.02,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axes[0].set_title(f"Mean Cosine Similarity by "
                      f"N ({mode.capitalize()} Mode)")
    axes[0].set_xlabel("Character N-Gram Size")
    axes[0].set_ylabel("Mean Cosine Similarity")
    axes[0].set_ylim(0, 1.08)
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.5)

    # Right: Similarity curves across document IDs for each N
    for n in n_values:
        mean_n = float(pd.Series(scores_by_n[n], dtype=float).mean())
        axes[1].plot(
            table_df["ID"],
            scores_by_n[n],
            marker="o" if len(table_df) <= 30 else None,
            markersize=4,
            linewidth=1.3,
            alpha=0.85,
            label=f"N={n} (mean={mean_n:.3f})",
        )
    axes[1].set_title(f"Similarity Across IDs by N ({mode.capitalize()} Mode)")
    axes[1].set_xlabel("Document Pair ID")
    axes[1].set_ylabel("Cosine Similarity")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend()

    n_tag = "N_" + "_".join(str(n) for n in n_values)

plt.tight_layout()
output_plot = os.path.abspath(f"cosine_similarity_{mode}_{n_tag}.png")
plt.savefig(output_plot, dpi=150)
plt.close(fig)
print(f"Saved plot to '{output_plot}'.")
