from __future__ import annotations

import json
import os

from Logic.preprocess import Preprocessor
from Logic.Scorer import Scorer
from Logic.indexer import Indexes, IndexTypes, Index_reader
from Logic.spell_correction import SpellCorrection


class SearchEngine:
    """Search engine that scores queries over characters/genres/description indexes."""

    def __init__(self, path: str = "indexes/"):
        self.path = path
        self.fields = [Indexes.CHARACTERS, Indexes.GENRES, Indexes.DESCRIPTION]

        self.document_indexes = {
            Indexes.CHARACTERS: Index_reader(path, Indexes.CHARACTERS).index,
            Indexes.GENRES: Index_reader(path, Indexes.GENRES).index,
            Indexes.DESCRIPTION: Index_reader(path, Indexes.DESCRIPTION).index,
        }

        print("Building vocabulary for spell correction...")
        spell_pkl_path = os.path.join(path, "spell_correction.pkl")
        raw_docs = self._load_spell_correction_corpus()
        self.spell_corrector = SpellCorrection(
            all_documents=raw_docs,
            load_path=spell_pkl_path,
            save_path=spell_pkl_path,
        )
        print(f"Spell correction initialized with {len(self.spell_corrector.word_counter)} unique terms.")

        self.tiered_index = {}
        for field in self.fields:
            try:
                self.tiered_index[field] = Index_reader(path, field, IndexTypes.TIERED).index
            except Exception:
                self.tiered_index[field] = {
                    "first_tier": self.document_indexes[field],
                    "second_tier": {},
                    "third_tier": {},
                }

        self.document_lengths_index = {
            Indexes.CHARACTERS: Index_reader(path, Indexes.CHARACTERS, IndexTypes.DOCUMENT_LENGTH).index,
            Indexes.GENRES: Index_reader(path, Indexes.GENRES, IndexTypes.DOCUMENT_LENGTH).index,
            Indexes.DESCRIPTION: Index_reader(path, Indexes.DESCRIPTION, IndexTypes.DOCUMENT_LENGTH).index,
        }
        self.documents_index = Index_reader(path, Indexes.DOCUMENTS).index

        try:
            self.metadata_index = Index_reader(path, Indexes.DOCUMENTS, IndexTypes.METADATA).index
        except Exception:
            self.metadata_index = {
                "document_count": len(self.documents_index),
                "average_document_length": {
                    field.value: (
                        sum(self.document_lengths_index[field].values()) / len(self.document_lengths_index[field])
                        if len(self.document_lengths_index[field]) > 0
                        else 0.0
                    )
                    for field in self.fields
                },
            }

    def search(
        self,
        query,
        method,
        weights,
        safe_ranking=True,
        max_results=10,
        smoothing_method=None,
        alpha=0.5,
        lamda=0.5,
    ):
        """Run spell correction + preprocessing, then return `(ranked_results, corrected_query)`."""
        corrected_query_str = self.spell_corrector.spell_check(query)
        query_tokens = Preprocessor().preprocess_text(corrected_query_str)

        method_str = str(method).strip()
        method_lower = method_str.lower()
        if method_lower in {"okapibm25", "okapi_bm25", "okapi-bm25", "okapi bm25"}:
            method_str = "okapi bm25"
        elif "." not in method_str and "-" in method_str:
            method_str = method_str.replace("-", ".")

        if method_lower == "unigram" and smoothing_method is None:
            smoothing_method = "mixture"

        scores = {field: {} for field in self.fields}

        if method_str.lower() == "unigram":
            self.find_scores_with_unigram_model(query_tokens, smoothing_method, weights, scores, alpha, lamda)
        elif safe_ranking:
            self.find_scores_with_safe_ranking(query_tokens, method_str, weights, scores)
        else:
            self.find_scores_with_unsafe_ranking(query_tokens, method_str, weights, max_results, scores)

        final_scores = {}
        self.aggregate_scores(weights, scores, final_scores)
        sorted_results = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
        top_results = sorted_results[:max_results] if max_results is not None else sorted_results
        return top_results, corrected_query_str

    def aggregate_scores(self, weights, scores, final_scores):
        """Combine per-field scores into one score using the provided field weights."""
        for field, weight in weights.items():
            if weight == 0 or field not in scores:
                continue
            for doc_id, score in scores[field].items():
                final_scores[doc_id] = final_scores.get(doc_id, 0.0) + weight * score

    def find_scores_with_unsafe_ranking(self, query, method, weights, max_results, scores):
        """Score using tiered indexes and stop early when enough docs are collected."""
        num_docs = self.metadata_index.get("document_count", len(self.documents_index))
        for field, weight in weights.items():
            if weight == 0:
                continue

            tiered_idx = self.tiered_index[field]
            doc_len = self.document_lengths_index[field]
            field_scores = {}

            for tier in ["first_tier", "second_tier", "third_tier"]:
                if tier not in tiered_idx:
                    continue

                scorer = Scorer(tiered_idx[tier], num_docs)
                if method.lower() == "okapi bm25":
                    avg_len = self._get_average_length(field)
                    tier_scores = scorer.compute_socres_with_okapi_bm25(query, avg_len, doc_len)
                else:
                    tier_scores = scorer.compute_scores_with_vector_space_model(query, method)

                field_scores = self.merge_scores(field_scores, tier_scores)
                if max_results and len(field_scores) >= max_results:
                    break

            scores[field] = field_scores

    def find_scores_with_safe_ranking(self, query, method, weights, scores):
        """Score using full inverted indexes."""
        num_docs = self.metadata_index.get("document_count", len(self.documents_index))
        for field, weight in weights.items():
            if weight == 0:
                continue

            scorer = Scorer(self.document_indexes[field], num_docs)
            if method.lower() == "okapi bm25":
                avg_len = self._get_average_length(field)
                doc_len = self.document_lengths_index[field]
                scores[field] = scorer.compute_socres_with_okapi_bm25(query, avg_len, doc_len)
            else:
                scores[field] = scorer.compute_scores_with_vector_space_model(query, method)

    def find_scores_with_unigram_model(self, query, smoothing_method, weights, scores, alpha=0.5, lamda=0.5):
        """Score documents with a unigram language model."""
        num_docs = self.metadata_index.get("document_count", len(self.documents_index))
        for field, weight in weights.items():
            if weight == 0:
                continue
            scorer = Scorer(self.document_indexes[field], num_docs)
            doc_len = self.document_lengths_index[field]
            scores[field] = scorer.compute_scores_with_unigram_model(query, smoothing_method, doc_len, alpha, lamda)

    def merge_scores(self, scores1, scores2):
        """Merge two score dicts by summing scores for shared document ids."""
        merged = dict(scores1)
        for doc_id, score in scores2.items():
            merged[doc_id] = merged.get(doc_id, 0.0) + score
        return merged

    def _get_average_length(self, field):
        """Return average length for a field from metadata, with a dynamic fallback."""
        avg_lengths = self.metadata_index.get("average_document_length", {})
        if field.value in avg_lengths:
            return avg_lengths[field.value]
        if field in avg_lengths:
            return avg_lengths[field]

        lengths = self.document_lengths_index[field]
        return sum(lengths.values()) / len(lengths) if len(lengths) > 0 else 0.0

    def _load_spell_correction_corpus(self):
        """Load raw corpus text for spell correction (prefers `crawled.json`)."""
        crawled_path = "crawled.json"
        if os.path.exists(crawled_path):
            try:
                with open(crawled_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                docs = []
                for book in data:
                    parts = [
                        book.get("title", ""),
                        book.get("author", ""),
                        book.get("description") if isinstance(book.get("description"), str) else "",
                        " ".join(book.get("genres", [])) if isinstance(book.get("genres"), list) else "",
                        " ".join(book.get("characters", [])) if isinstance(book.get("characters"), list) else "",
                    ]
                    docs.append(" ".join(parts))

                if docs:
                    return docs
            except Exception:
                pass

        vocabulary = set()
        for field_index in self.document_indexes.values():
            vocabulary.update(field_index.keys())
        return list(vocabulary)


if __name__ == "__main__":
    search_engine = SearchEngine()
    query = "magik adventur"
    method = "lnc.ltc"
    weights = {Indexes.CHARACTERS: 1, Indexes.GENRES: 1, Indexes.DESCRIPTION: 1}
    result, corrected_query = search_engine.search(query, method, weights)
    print(f"Original Query: '{query}'")
    print(f"Corrected Query: '{corrected_query}'")
    print("Search Results:")
    print(result)
