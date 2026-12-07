"""N-gram similarity with the ngram library (NGram.compare).

Note: this is NOT cosine similarity. NGram.compare computes a Jaccard-style
score on padded character n-grams: shared n-grams / all distinct n-grams.
"""
from ngram import NGram

from similarity_pipeline import run


def ngram_similarity(text_a: str, text_b: str, n: int) -> float:
    return NGram.compare(text_a, text_b, N=n)


if __name__ == "__main__":
    run(ngram_similarity,
        metric_label="N-gram (Jaccard) Similarity",
        file_prefix="ngram_similarity")
