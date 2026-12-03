import copy
import json
import os
import time
from collections import Counter, defaultdict

from .indexes_enum import Indexes


class Index:
    """Build, store, and validate document and inverted indexes."""

    def __init__(self, preprocessed_documents: list):
        """Initialize the indexer and build all indexes in memory."""
        print("[INFO] Initializing Indexer...")
        self.preprocessed_documents = preprocessed_documents
        self.index = self._build_all_indexes()
        print("[INFO] All indexes built successfully.")

    def _build_all_indexes(self) -> dict:
        """Build all required index structures and return them as one dictionary."""
        return {
            Indexes.DOCUMENTS.value: self.index_documents(),
            Indexes.TITLE.value: self._create_inverted_index(Indexes.TITLE.value),
            Indexes.CHARACTERS.value: self._create_inverted_index(Indexes.CHARACTERS.value),
            Indexes.GENRES.value: self._create_inverted_index(Indexes.GENRES.value),
            Indexes.DESCRIPTION.value: self._create_inverted_index(Indexes.DESCRIPTION.value),
            Indexes.AUTHOR.value: self._create_inverted_index(Indexes.AUTHOR.value),
        }

    def _create_inverted_index(self, field: str) -> dict:
        """Build an inverted index for a single field as `{term: {doc_id: tf}}`."""
        print(f"  [INFO] Building inverted index for field: '{field}'...")
        inverted_index = defaultdict(dict)

        for doc in self.preprocessed_documents:
            doc_id = doc.get("id")
            tokens = doc.get(field, [])
            if not doc_id or not tokens:
                continue

            term_frequencies = Counter(tokens)
            for term, tf in term_frequencies.items():
                inverted_index[term][doc_id] = tf

        return dict(inverted_index)

    def index_documents(self) -> dict:
        """Build a direct lookup index `{doc_id: document}`."""
        print("  [INFO] Building documents direct lookup index...")
        return {doc["id"]: doc for doc in self.preprocessed_documents}

    def get_posting_list(self, word: str, index_type: str) -> list:
        """Return document IDs containing `word` in the selected index field."""
        try:
            return list(self.index.get(index_type, {}).get(word, {}).keys())
        except Exception:
            return []

    def add_document_to_index(self, document: dict):
        """Dynamically add one document to all indexes."""
        doc_id = document.get("id")
        if not doc_id:
            print("[WARNING] Document without ID cannot be added.")
            return

        self.index[Indexes.DOCUMENTS.value][doc_id] = document

        fields_to_index = [
            Indexes.TITLE,
            Indexes.CHARACTERS,
            Indexes.GENRES,
            Indexes.DESCRIPTION,
            Indexes.AUTHOR,
        ]
        for field_enum in fields_to_index:
            field = field_enum.value
            tokens = document.get(field, [])
            if not tokens:
                continue

            term_frequencies = Counter(tokens)
            for term, tf in term_frequencies.items():
                self.index[field].setdefault(term, {})[doc_id] = tf

    def remove_document_from_index(self, document_id: int):
        """Dynamically remove one document from all indexes."""
        doc_to_remove = self.index[Indexes.DOCUMENTS.value].pop(document_id, None)
        if not doc_to_remove:
            print(f"[WARNING] Document with ID '{document_id}' not found for removal.")
            return

        fields_to_index = [
            Indexes.TITLE,
            Indexes.CHARACTERS,
            Indexes.GENRES,
            Indexes.DESCRIPTION,
            Indexes.AUTHOR,
        ]
        for field_enum in fields_to_index:
            field = field_enum.value
            tokens = doc_to_remove.get(field, [])
            if not tokens:
                continue

            for term in set(tokens):
                if term in self.index[field] and document_id in self.index[field][term]:
                    del self.index[field][term][document_id]
                    if not self.index[field][term]:
                        del self.index[field][term]

    def store_index(self, path: str, index_name: str):
        """Persist one index as JSON under `path`."""
        if index_name not in self.index:
            raise ValueError(f"Invalid index name: '{index_name}'")

        if not os.path.exists(path):
            os.makedirs(path)

        file_path = os.path.join(path, f"{index_name}.json")
        print(f"[INFO] Storing index '{index_name}' to '{file_path}'...")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.index[index_name], f, indent=4)
        print("  [INFO] Done.")

    def load_index(self, path: str, index_name: str):
        """Load one index JSON file back into memory."""
        file_path = os.path.join(path, f"{index_name}.json")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Index file not found: '{file_path}'")

        print(f"[INFO] Loading index '{index_name}' from '{file_path}'...")
        with open(file_path, "r", encoding="utf-8") as f:
            loaded_index = json.load(f)

            # JSON object keys are strings, so numeric doc ids must be converted back.
            if index_name == Indexes.DOCUMENTS.value:
                self.index[index_name] = {int(k): v for k, v in loaded_index.items()}
            else:
                final_inverted_index = {}
                for term, postings in loaded_index.items():
                    final_inverted_index[term] = {int(doc_id): tf for doc_id, tf in postings.items()}
                self.index[index_name] = final_inverted_index
        print("  [INFO] Done.")

    def check_add_remove_is_correct(self):
        """Verify add/remove correctness by round-tripping a synthetic document."""
        print("\n--- [TEST] Running Add/Remove Correctness Check ---")
        dummy_document = {
            "id": 10000,
            "title": ["superman"],
            "author": ["dc"],
            "characters": ["sandman", "robin"],
            "genres": ["mystery", "crime"],
            "description": ["good", "stuff"],
        }
        index_before_add = copy.deepcopy(self.index)

        self.add_document_to_index(dummy_document)
        self.remove_document_from_index(dummy_document["id"])

        if self.index == index_before_add:
            print("[SUCCESS] Add and Remove functions are correct.")
        else:
            print("[FAILURE] Add and Remove functions are INCORRECT.")

    def check_if_indexing_is_good(self, index_type: str, check_word: str):
        """Compare index correctness and speed against brute-force scanning."""
        print(
            f"\n--- [TEST] Running Indexing Speed/Correctness Check for field '{index_type}' and word '{check_word}' ---"
        )

        brute_force_start = time.time()
        expected_docs = set()
        for document in self.preprocessed_documents:
            tokens = document.get(index_type, [])
            if check_word in tokens:
                expected_docs.add(document["id"])
        brute_force_time = time.time() - brute_force_start

        index_start = time.time()
        posting_list = self.get_posting_list(check_word, index_type)
        index_time = time.time() - index_start

        print(f"Brute force time: {brute_force_time:.6f} seconds")
        print(f"Index search time: {index_time:.6f} seconds")

        if expected_docs == set(posting_list):
            print("[SUCCESS] Indexing correctness is confirmed.")
            if index_time < brute_force_time:
                print("[SUCCESS] Indexing performance is good (faster than brute force).")
            else:
                print("[WARNING] Indexing performance is not better than brute force.")
        else:
            print("[FAILURE] Indexing correctness is WRONG.")


def main():
    """Run indexing pipeline from preprocessed documents and store artifacts."""
    preprocessed_file = "preprocessed_deduplicated.json"
    index_storage_path = "indexes/"

    print(f"[INFO] Loading data from '{preprocessed_file}'...")
    try:
        with open(preprocessed_file, "r", encoding="utf-8") as f:
            documents = json.load(f)
    except FileNotFoundError:
        print(f"[ERROR] The file '{preprocessed_file}' was not found.")
        print("[ERROR] Please run the preprocess.py script first.")
        return
    except json.JSONDecodeError:
        print(f"[ERROR] The file '{preprocessed_file}' is not a valid JSON file.")
        return

    indexer = Index(documents)

    indexer.check_if_indexing_is_good(index_type=Indexes.DESCRIPTION.value, check_word="harri")
    indexer.check_if_indexing_is_good(index_type=Indexes.CHARACTERS.value, check_word="dumbledor")
    indexer.check_add_remove_is_correct()

    print("\n--- [INFO] Storing all indexes to disk ---")
    for index_name in indexer.index.keys():
        indexer.store_index(path=index_storage_path, index_name=index_name)

    print("\n--- [INFO] Verifying stored indexes by loading them back ---")
    verification_indexer = Index([])
    for index_name in indexer.index.keys():
        verification_indexer.load_index(path=index_storage_path, index_name=index_name)

    if verification_indexer.index == indexer.index:
        print("\n[SUCCESS] Verification successful: Loaded indexes match the original ones.")
    else:
        print("\n[FAILURE] Verification failed: Loaded indexes DO NOT match the original ones.")

    print("\n--- [INFO] Generating Document Lengths ---")
    try:
        from .document_lengths_index import DocumentLengthsIndex

        DocumentLengthsIndex(index_storage_path)
        print("[SUCCESS] Document lengths generated and stored.")
    except Exception as e:
        print(f"[ERROR] Could not generate document lengths: {e}")


if __name__ == "__main__":
    main()
