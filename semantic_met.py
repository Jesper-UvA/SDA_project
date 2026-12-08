# Using this as a staring point:
# https://medium.com/@merobi/evaluating-semantic-text-similarity-using-sbert-and-nltk-18f08e51566d
# run "hf download BAAI/bge-m3 --exclude "onnx/*" --exclude "imgs/*""
# to download model

import os
import pandas as pd
from sentence_transformers import SentenceTransformer

data_dir = "Webis-CPC-11"
batch_size = 8
output_csv = "semantic_similarities.csv"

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
# subset = df[(df["ID"] >= 1) & (df["ID"] <= 40)].copy()
if subset.empty:
    raise SystemExit("No matching rows to evaluate or plot.")

model = SentenceTransformer(
    "BAAI/bge-m3",
    local_files_only=True,
    trust_remote_code=False,
    similarity_fn_name="cosine"
)


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip().lower()


# Pre-load non-empty texts for selected subset pairs
valid_pairs = []
texts1 = []
texts2 = []

for _, row in subset.iterrows():
    orig_text = read_text(row["Original_Path"])
    para_text = read_text(row["Paraphrased_Path"])

    # Check for empty documents
    if not orig_text.strip() or not para_text.strip():
        print("======================")
        print("Pair ID:", row["ID"])
        print("Empty document. Skipping pair.")
        continue

    valid_pairs.append({
        "ID": row["ID"],
        "Original_File": row["Original_File"],
        "Paraphrased_File": row["Paraphrased_File"],
    })
    texts1.append(orig_text)
    texts2.append(para_text)

if not valid_pairs:
    raise SystemExit("No non-empty pairs to evaluate.")


print("Maximum model token length:", model.max_seq_length)
print("Embedding dimensions:", model.get_embedding_dimension())
print("Similarity metric:", model.similarity_fn_name)


embeddings1 = model.encode(
    texts1,
    batch_size=batch_size,
    normalize_embeddings=True,
    show_progress_bar=len(texts1) > batch_size,
)
embeddings2 = model.encode(
    texts2,
    batch_size=batch_size,
    normalize_embeddings=True,
    show_progress_bar=len(texts2) > batch_size,
)


similarities = (embeddings1 * embeddings2).sum(axis=1)


results = []
for pair, score in zip(valid_pairs, similarities):
    score_val = float(score)
    results.append({
        "ID": pair["ID"],
        "Original_File": pair["Original_File"],
        "Paraphrased_File": pair["Paraphrased_File"],
        "Semantic_Similarity": score_val,
    })

    print("======================")
    print("Pair ID:", pair["ID"])
    print("Original:", pair["Original_File"])
    print("Paraphrase:", pair["Paraphrased_File"])
    print(f"Semantic similarity: {score_val:.4f}")

new_df = pd.DataFrame(results)

if os.path.exists(output_csv):
    existing_df = pd.read_csv(output_csv)
    combined_df = pd.concat([existing_df, new_df], ignore_index=True)
    # Keep the newest score if the same ID is re-evaluated
    combined_df = combined_df.drop_duplicates(subset=["ID"], keep="last")
    combined_df = combined_df.sort_values("ID").reset_index(drop=True)
else:
    combined_df = new_df.sort_values("ID").reset_index(drop=True)

combined_df.to_csv(output_csv, index=False)
print("======================")
print(f"Updated '{output_csv}' ({len(results)} processed;"
      f" {len(combined_df)} total rows).")
