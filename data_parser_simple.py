import os
import glob
import pandas as pd

data_dir = "Webis-CPC-11"

# Sort numerically by ID (1, 2, 3...)
orig_files = sorted(
    glob.glob(os.path.join(data_dir, "**", "*-original.txt"), recursive=True),
    key=lambda p: int(os.path.basename(p).split("-")[0])
)

rows = []
for orig_path in orig_files:
    base = orig_path[:-len("-original.txt")]
    para_path = base + "-paraphrase.txt"
    meta_path = base + "-metadata.txt"

    plagiarized = "No"
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8", errors="ignore") as f:
            if "Paraphrase: Yes" in f.read():
                plagiarized = "Yes"

    rows.append({
        "ID": int(os.path.basename(orig_path).split("-")[0]),
        "Original_File": os.path.basename(orig_path),
        "Suspect_File": os.path.basename(para_path),
        "Plagiarized": plagiarized
    })

df = pd.DataFrame(rows)

print(f"Loaded {len(df)} pairs (IDs 1 to {df['ID'].max()}).")
choice = input("Enter ID (e.g. 50), range"
               " (e.g. 1010-1030), or 'all': ").strip().lower()

if choice == "all":
    subset = df
elif "-" in choice:
    start, end = map(int, choice.split("-"))
    subset = df[(df["ID"] >= start) & (df["ID"] <= end)]
else:
    target = int(choice)
    subset = df[df["ID"] == target]

print("\n" + subset[["Original_File",
                     "Suspect_File", "Plagiarized"]].to_string(index=False))
