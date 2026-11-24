import pandas as pd

df = pd.read_csv("data/file_information.csv")

# Translate the existing CSV codes into readable labels
df["Task"] = df["Task"].str.upper()
df["Category"] = df["Category"].map({
    "orig": "Original Source",
    "non": "Not Plagiarized",
    "heavy": "Heavy Revision",
    "light": "Light Revision",
    "cut": "Cut & Paste"
})

pd.set_option("display.max_rows", None)
pd.set_option("display.width", 1000)
pd.set_option("display.colheader_justify", "left")

print(df.to_string(index=False))
