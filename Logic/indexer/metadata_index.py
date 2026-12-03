import json

from .indexes_enum import Indexes, IndexTypes


class Metadata_index:
    """Build and persist collection-level metadata used by ranking models."""

    def __init__(self, data_path: str = "preprocessed.json", index_path: str = "indexes/"):
        self.documents = self.read_documents(data_path)
        self.metadata_index = self.create_metadata_index()
        self.store_metadata_index(index_path)
        print("Metadata index created and stored successfully.")

    def read_documents(self, path: str):
        """Load preprocessed documents from disk."""
        try:
            with open(path, "r", encoding="utf-8") as f:
                documents = json.load(f)
            print(f"Successfully read {len(documents)} documents from '{path}'.")
            return documents
        except FileNotFoundError:
            print(f"ERROR: Data file not found at '{path}'. Cannot create metadata index.")
            return []
        except json.JSONDecodeError:
            print(f"ERROR: Could not decode JSON from '{path}'.")
            return []

    def create_metadata_index(self):
        """Create document count and average field-length metadata."""
        if not self.documents:
            print("WARNING: No documents loaded, creating an empty metadata index.")
            return {
                "average_document_length": {
                    "characters": 0,
                    "genres": 0,
                    "description": 0,
                },
                "document_count": 0,
            }

        return {
            "average_document_length": {
                "characters": self.get_average_document_field_length("characters"),
                "genres": self.get_average_document_field_length("genres"),
                "description": self.get_average_document_field_length("description"),
            },
            "document_count": len(self.documents),
        }

    def get_average_document_field_length(self, where: str) -> float:
        """Return average tokenized length for the given field."""
        if not self.documents:
            return 0.0

        total_length = 0
        doc_count_with_field = 0
        for doc in self.documents:
            field_content = doc.get(where)
            if field_content and isinstance(field_content, list):
                total_length += len(field_content)
                doc_count_with_field += 1

        return total_length / doc_count_with_field if doc_count_with_field > 0 else 0.0

    def store_metadata_index(self, path: str):
        """Persist metadata index as JSON."""
        if not path.endswith("/"):
            path += "/"

        file_path = path + Indexes.DOCUMENTS.value + "_" + IndexTypes.METADATA.value + "_index.json"
        with open(file_path, "w") as file:
            json.dump(self.metadata_index, file, indent=4)
