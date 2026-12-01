

from ngram import NGram


def demo_direct_comparison() -> None:
    print("=== 1. Direct String Comparison ===")
    pairs = [
        ("Warszawa", "Warszawa"),
        ("Warszawska", "Warszawa"),
        ("Wawa", "Warszawa"),
        ("ham", "spam"),
        ("supercalifragilistic", "supercalifragislislistic"),
    ]
    for a, b in pairs:
        score = NGram.compare(a, b)
        print(f"NGram.compare({a!r}, {b!r}) -> {score:.4f}")
    print()


def demo_search_and_find() -> None:
    print("=== 2. Indexing, search(), and find() ===")
    cities = NGram(["Warszawa", "Warszawska",
                    "Wawa", "Kraków", "Gdańsk", "Wrocław"])

    query = "Warszawsk"
    print(f"Query: {query!r}")
    print("All matches (threshold=0.2):", cities.search(query, threshold=0.2))
    print("Single best match via find():", cities.find(query, threshold=0.2))
    print("No match above high threshold:",
          cities.find("Tokyo", threshold=0.5))
    print()


def demo_parameters() -> None:
    print("=== 3. Tuning N, warp, and key ===")
    # N controls n-gram size (default N=3)
    print("N=2 compare('night', 'nacht'):",
          round(NGram.compare("night", "nacht", N=2), 4))
    print("N=3 compare('night', 'nacht'):",
          round(NGram.compare("night", "nacht", N=3), 4))

    # warp > 1.0 boosts scores for shorter strings
    print("warp=1.0 compare('ham', 'spam'):",
          round(NGram.compare("ham", "spam", warp=1.0), 4))
    print("warp=2.0 compare('ham', 'spam'):",
          round(NGram.compare("ham", "spam", warp=2.0), 4))

    names = NGram(["Alice", "Alicia", "Bob", "Bobby"], key=str.lower)
    print("Case-insensitive search('ALIC'):",
          names.search("ALIC", threshold=0.2))

    # Indexing dictionaries using a key function
    users = [
        {"id": 1, "name": "Jesper"},
        {"id": 2, "name": "Jasper"},
        {"id": 3, "name": "Kasper"},
    ]

    user_records = [(u["id"], u["name"]) for u in users]
    user_index = NGram(user_records, key=lambda rec: rec[1].lower())
    print("Tuple record search('jespr'):",
          user_index.search("jespr", threshold=0.3))
    print()


def demo_tokenization_internals() -> None:
    print("=== 4. Padding and N-Gram Splitting Internals ===")
    index = NGram(N=3, pad_char="$")
    padded = index.pad("kota")
    grams = list(index.split("kota"))
    print("Padded 'kota':", padded)
    print("3-grams of 'kota':", grams)
    print("Items sharing n-grams:",
          NGram(["kota", "kot", "pies"]).items_sharing_ngrams("kotek"))
    print()


def demo_set_operations() -> None:
    print("=== 5. Set Operations (NGram subclasses set) ===")
    group_a = NGram(["python", "cython", "jython"])
    group_b = NGram(["python", "rust", "go"])

    group_a.add("pypy")
    print("After add('pypy'), 'pypy' in group_a:", "pypy" in group_a)

    combined = group_a.union(group_b)
    print("Combined search('pythn'):", combined.search("pythn", threshold=0.3))

    group_a.discard("jython")
    print("Remaining items in group_a:", sorted(group_a))
    print()


if __name__ == "__main__":
    demo_direct_comparison()
    demo_search_and_find()
    demo_parameters()
    demo_tokenization_internals()
    demo_set_operations()
