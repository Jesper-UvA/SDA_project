"""Cosine similarity between character n-gram count vectors."""
import math
from collections import Counter

from similarity_pipeline import run


def char_ngrams(text: str, n: int) -> Counter:
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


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


if __name__ == "__main__":
    run(cosine_similarity,
        metric_label="Cosine Similarity",
        file_prefix="cosine_similarity")
