# Using this as a staring point:
# https://medium.com/@merobi/evaluating-semantic-text-similarity-using-sbert-and-nltk-18f08e51566d
# run "hf download BAAI/bge-m3 --exclude "onnx/*" --exclude "imgs/*""
# to download model

import pandas as pd
import os
from sentence_transformers import SentenceTransformer
from time import perf_counter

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

model = SentenceTransformer(
    "BAAI/bge-m3",
    local_files_only=True,
    trust_remote_code=False,
    similarity_fn_name="cosine"
)

print(f"Loaded {len(df)} pairs (IDs 1 to {df['ID'].max()}).")

mode = input("Enter mode ('(b)aseline' or '(p)lagiarism'): ").strip().lower()

if mode not in {"b", "p"}:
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


def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip().lower()


# Build lookup for baseline comparisons (unrelated original files)
all_orig_paths = df["Original_Path"].tolist()
all_orig_names = df["Original_File"].tolist()
id_to_pos = {row_id: idx for idx, row_id in enumerate(df["ID"])}

# Pre-load texts for selected subset pairs
pair_records = []
for _, row in subset.iterrows():
    orig_text = read_text(row["Original_Path"])

    if mode == "p":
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

print("Maximum model token length:", model.max_seq_length)
print("Embedding dimensions:", model.get_embedding_dimension())
print("Similarity metric:", model.similarity_fn_name)


def encode_texts(text1, text2):
    embeddings1 = model.encode(text1)
    embeddings2 = model.encode(text2)
    return embeddings1, embeddings2


def produce_similarities(embeddings1, embeddings2):
    similarities = model.similarity(embeddings1, embeddings2)
    return similarities


for pair in pair_records:
    print("======================")
    print("Pair ID:", pair["ID"])
    print("Original:", pair["Original_File"])
    print("Compared with:", pair["Compared_With"])

    text1 = pair["orig_text"]
    text2 = pair["target_text"]

    # Check for empty documents
    if not text1.strip() or not text2.strip():
        print("Empty document. Skipping pair.")
        continue

    # Encode entire documents
    embeddings1, embeddings2 = encode_texts(text1, text2)

    # Calculate semantic similarity
    similarities = produce_similarities(embeddings1, embeddings2)

    # Print similarity score
    print(f"Semantic similarity: {similarities.item():.4f}")

    start_time = perf_counter()

    embeddings1, embeddings2 = encode_texts(text1, text2)
    similarities = produce_similarities(embeddings1, embeddings2)
    score = similarities.item()

    end_time = perf_counter()
    runtime = end_time - start_time

    print(f"Semantic similarity: {score:.4f}")
    print(f"Runtime: {runtime:.4f} seconds")
