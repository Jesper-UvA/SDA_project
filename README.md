# SDA Project — Lexical vs. Semantic Plagiarism Detection

This project compares **character n-gram cosine similarity** (lexical matching) against **`BAAI/bge-m3` dense embeddings** (semantic matching) on the **Webis-CPC-11** paraphrase corpus. It includes modular Python scripts to parse dataset metadata, compute baseline and paraphrase similarity scores, run statistical hypothesis tests, and generate comparison plots. You will need to have the dataset in a subfolder called Webis-CPC-11.

To run it properly, install the following dependencies on your machine: matplotlib, numpy, pandas, scikit-learn, scipy and sentence-transformers using the following command: `pip install matplotlib numpy pandas scikit-learn scipy sentence-transformers`.

After that, to run the semantic comparison, download the model used to analyse the text with the command: `hf download BAAI/bge-m3 --exclude "onnx/*" --exclude "imgs/*"`

To use the code, simply run the command `python filename.py`, depending on the file you wish to run. When a file is running, it will ask the specifics about what test you wish to run with the method of the file. It also always asks which IDs and which files you wish to analyze. Before being able to run the plot.py code you will need to run the following processes, since we need the following few csv files: `baseline_results_N3.csv, plagiarism_results_N3.csv, semantic_similarities.csv, plagiarism_results_N_2_3_4_5.csv`. These are acquired by running the following code files in the following ways:

- Cosine similarity, mode baseline, all IDs and ngram size 3
- Cosine similarity, mode plagiarism, all IDs and ngram size 3
- Cosine similarity, mode plagiarism, all IDs and ngram size 2,3,4,5
- Semantic similarity, all IDs (might take some time)

Sadly, we were not able to upload the resulting CSV-files to GitHub due to the size limit per file GitHub has. 

---

## Project Structure

```text
SDA_project/
├── Webis-CPC-11/              # Dataset directory (place here before running)
├── data_parser_simple.py      # Parses Webis-CPC-11 metadata into JSON and inspects pairs
├── cosine_sim.py              # Computes character n-gram cosine similarity (baseline & plagiarism)
├── semantic_met.py            # Computes semantic similarity using BAAI/bge-m3 embeddings
├── plot.py                    # Runs statistical tests and generates comparison figures
├── README.md                  # Project documentation and quickstart guide
└── (Generated outputs)
    ├── webis_cpc_11_parsed.json
    ├── baseline_results_N3.csv
    ├── plagiarism_results_N3.csv
    ├── plagiarism_results_N_2_3_4_5.csv
    ├── semantic_similarities.csv
    ├── slide7_distributions_and_scatter.png
    ├── slide8_threshold_misses.png
    └── slide9_ngram_and_runtime.png
```


