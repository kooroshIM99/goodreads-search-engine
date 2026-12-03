import json

from .index_reader import Index_reader
from .indexes_enum import Indexes, IndexTypes


class Tiered_index:
    """Build and store tiered versions of inverted indexes using TF thresholds."""

    def __init__(self, path: str = "indexes/"):
        self.index = {
            Indexes.CHARACTERS: Index_reader(path, index_name=Indexes.CHARACTERS).index,
            Indexes.GENRES: Index_reader(path, index_name=Indexes.GENRES).index,
            Indexes.DESCRIPTIONS: Index_reader(path, index_name=Indexes.DESCRIPTIONS).index,
        }

        self.tiered_index = {
            Indexes.CHARACTERS: self.convert_to_tiered_index(3, 2, Indexes.CHARACTERS),
            Indexes.DESCRIPTIONS: self.convert_to_tiered_index(10, 5, Indexes.DESCRIPTIONS),
            Indexes.GENRES: self.convert_to_tiered_index(2, 1, Indexes.GENRES),
        }
        self.store_tiered_index(path, Indexes.CHARACTERS)
        self.store_tiered_index(path, Indexes.DESCRIPTIONS)
        self.store_tiered_index(path, Indexes.GENRES)
        print("Tiered indexes created and stored successfully.")

    def convert_to_tiered_index(self, first_tier_threshold: int, second_tier_threshold: int, index_name):
        """Split one index into first/second/third tiers based on posting TF values."""
        if index_name not in self.index:
            raise ValueError("Invalid index type")

        current_index = self.index[index_name]
        first_tier = {}
        second_tier = {}
        third_tier = {}

        for term, postings in current_index.items():
            first_tier[term] = []
            second_tier[term] = []
            third_tier[term] = []

            for doc_id, tf in postings:
                if tf >= first_tier_threshold:
                    first_tier[term].append([doc_id, tf])
                elif tf >= second_tier_threshold:
                    second_tier[term].append([doc_id, tf])
                else:
                    third_tier[term].append([doc_id, tf])

        return {
            "first_tier": first_tier,
            "second_tier": second_tier,
            "third_tier": third_tier,
        }

    def store_tiered_index(self, path: str, index_name):
        """Persist one tiered index as JSON."""
        file_path = path + index_name.value + "_" + IndexTypes.TIERED.value + "_index.json"
        with open(file_path, "w") as file:
            json.dump(self.tiered_index[index_name], file, indent=4)
