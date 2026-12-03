import csv
import json
import re
import string

from nltk.stem.porter import PorterStemmer
from nltk.tokenize import word_tokenize


class Preprocessor:
    """Normalize, tokenize, stopword-filter, and stem text fields."""

    def __init__(self, stopwords_path: str = "Logic/stopwords.txt"):
        self.url_pattern = re.compile(r"https?://\S+|www\.\S+")
        self.punc_table = str.maketrans("", "", string.punctuation)
        self.stemmer = PorterStemmer()
        self.stopwords = self._load_stopwords(stopwords_path)
        print(f"Loaded {len(self.stopwords)} stopwords.")

    def _load_stopwords(self, path: str) -> set:
        """Load stopwords from a plain-text file."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                return set(line.strip() for line in f)
        except FileNotFoundError:
            print(f"CRITICAL WARNING: Stopwords file not found at '{path}'. No stopwords will be removed.")
            return set()

    def normalize(self, text: str) -> str:
        """Remove URLs and punctuation, then lowercase the text."""
        text = self.url_pattern.sub("", text)
        text = text.lower()
        text = text.translate(self.punc_table)
        return text

    def remove_stopwords(self, tokens: list[str]) -> list[str]:
        """Remove stopwords from an already tokenized list."""
        return [token for token in tokens if token not in self.stopwords]

    def preprocess_text(self, text: str) -> list[str]:
        """Apply full preprocessing pipeline to a single string."""
        normalized_text = self.normalize(text)
        tokens = word_tokenize(normalized_text)
        tokens = self.remove_stopwords(tokens)
        tokens = [self.stemmer.stem(token) for token in tokens]
        return tokens


def csv_to_json(csv_path: str, json_path: str) -> list[dict]:
    """Read the source CSV and write normalized document objects into JSON."""
    docs = []

    def _parse_list_string(text: str) -> list[str]:
        if not text or not isinstance(text, str):
            return []
        return [item.strip() for item in text.strip("[]'\"").split(",") if item.strip()]

    print(f"Reading and converting '{csv_path}'...")
    with open(csv_path, mode="r", encoding="utf-8") as infile:
        reader = csv.DictReader(infile)
        for row in reader:
            try:
                docs.append(
                    {
                        "id": int(row.get("bookId", 0)),
                        "title": row.get("title", ""),
                        "author": row.get("author", ""),
                        "rating": float(row.get("rating", 0.0)),
                        "description": row.get("description", ""),
                        "genres": _parse_list_string(row.get("genres", "")),
                        "characters": _parse_list_string(row.get("characters", "")),
                    }
                )
            except (ValueError, TypeError) as e:
                print(f"Skipping row due to data conversion error: {e}. Row: {row}")

    with open(json_path, "w", encoding="utf-8") as outfile:
        json.dump(docs, outfile, indent=4)
    print(f"Successfully converted CSV to '{json_path}'. Total documents: {len(docs)}")
    return docs


def preprocess_docs(docs: list[dict]):
    """Preprocess text fields in-place for all documents."""
    preprocessor = Preprocessor()
    string_fields = ["title", "description", "author"]
    list_fields = ["genres", "characters"]

    print("Starting document preprocessing...")
    for i, doc in enumerate(docs, 1):
        if i % 500 == 0 or i == len(docs):
            print(f"  - Processing document {i}/{len(docs)}...")

        for field in string_fields:
            content = doc.get(field)
            if content:
                doc[field] = preprocessor.preprocess_text(content)

        for field in list_fields:
            content_list = doc.get(field)
            if content_list:
                processed_tokens = [token for item in content_list for token in preprocessor.preprocess_text(item)]
                doc[field] = sorted(list(set(processed_tokens)))

    print("Document preprocessing completed.")


if __name__ == "__main__":
    crawled_docs = csv_to_json(csv_path="top_3000_rated_books.csv", json_path="crawled.json")
    preprocess_docs(crawled_docs)

    preprocessed_path = "preprocessed.json"
    with open(preprocessed_path, "w", encoding="utf-8") as f:
        json.dump(crawled_docs, f, indent=4)

    print(f"\nSuccessfully saved preprocessed data to '{preprocessed_path}'.")
