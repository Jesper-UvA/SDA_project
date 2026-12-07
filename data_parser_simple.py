import json
import os
import re
import pandas as pd

data_dir = "Webis-CPC-11"
output_json = "webis_cpc_11_parsed.json"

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
    base = orig_path[:-len("-original.txt")]
    para_path = base + "-paraphrase.txt"
    meta_path = base + "-metadata.txt"

    paraphrase_accepted = "No"
    work_time = None

    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
            meta_content = f.read()

        if "Paraphrase: Yes" in meta_content:
            paraphrase_accepted = "Yes"

        match = re.search(r"WorkTimeInSeconds\s*:\s*([0-9]+(?:\.[0-9]+)?)",
                          meta_content)
        if match:
            val_str = match.group(1)
            work_time = float(val_str) if "." in val_str else int(val_str)

    rows.append({
        "ID": pair_id,
        "Original_File": os.path.basename(orig_path),
        "Paraphrased_File": os.path.basename(para_path),
        "ParaphraseAccepted": paraphrase_accepted,
        "WorkTimeInSeconds": work_time,
    })

with open(output_json, "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)

df = pd.DataFrame(rows)

print(
    f"Loaded {len(df)} pairs "
    f"(IDs 1 to {df['ID'].max()}) and saved to '{output_json}'."
    )

choice = input(
    "Enter ID (e.g. 50), range (e.g. 1010-1030), or 'all': "
    ).strip().lower()

if choice == "all":
    subset = df
elif "-" in choice:
    start, end = map(int, choice.split("-"))
    subset = df[(df["ID"] >= start) & (df["ID"] <= end)]
else:
    target = int(choice)
    subset = df[df["ID"] == target]

print("\n" + subset[[
    "Original_File",
    "Paraphrased_File",
    "ParaphraseAccepted",
    "WorkTimeInSeconds"
]].to_string(index=False))
