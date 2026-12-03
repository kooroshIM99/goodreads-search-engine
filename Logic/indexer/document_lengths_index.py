import json

from .index_reader import Index_reader
from .indexes_enum import Indexes, IndexTypes


class DocumentLengthsIndex:
    """Compute and persist per-document field lengths for ranking models."""

    def __init__(self, path: str = "index/"):
        self.documents_index = Index_reader(path, index_name=Indexes.DOCUMENTS).index
        self.document_length_index = {
            Indexes.CHARACTERS: self.get_documents_length(Indexes.CHARACTERS.value),
            Indexes.GENRES: self.get_documents_length(Indexes.GENRES.value),
            Indexes.DESCRIPTION: self.get_documents_length(Indexes.DESCRIPTION.value),
        }
        self.store_document_lengths_index(path, Indexes.CHARACTERS)
        self.store_document_lengths_index(path, Indexes.GENRES)
        self.store_document_lengths_index(path, Indexes.DESCRIPTION)

    def get_documents_length(self, where: str):
        """Return `{doc_id: field_length}` for the selected field."""
        return {doc_id: len(doc_data.get(where, [])) for doc_id, doc_data in self.documents_index.items()}

    def store_document_lengths_index(self, path: str, index_name: Indexes):
        """Persist a field-length index as JSON."""
        file_path = path + index_name.value + "_" + IndexTypes.DOCUMENT_LENGTH.value + ".json"
        with open(file_path, "w") as file:
            json.dump(self.document_length_index[index_name], file, indent=4)


if __name__ == "__main__":
    DocumentLengthsIndex("../../indexes/")
    print("Document lengths index stored successfully.")
