import json
import os

from .indexes_enum import Indexes, IndexTypes


class Index_reader:
    """Load a specific index file from disk."""

    def __init__(self, path: str, index_name: Indexes, index_type: IndexTypes = None):
        self.path = path
        self.index_name = index_name
        self.index_type = index_type
        self.index = self.get_index()

    def get_index(self):
        """Return the loaded JSON index as a dictionary."""
        file_name = self.index_name.value
        if self.index_type is not None:
            file_name = f"{file_name}_{self.index_type.value}"

        absolute_path = os.path.join(self.path, f"{file_name}.json")
        with open(absolute_path, "r", encoding="utf-8") as file:
            return json.load(file)
