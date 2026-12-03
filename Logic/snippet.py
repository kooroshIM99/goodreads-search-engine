import string
from collections import deque
from typing import Callable, List, Tuple, Dict

class Snippet:
    """
    A class to generate relevant text snippets from documents based on a search query.
    
    It uses a single-pass sliding window with a 'lag' mechanism to ensure keywords
    at the very beginning and very end of documents are treated as potential centers.
    """

    def __init__(self, normalize_function: Callable, remove_stopword_function: Callable, number_of_words_on_each_side: int = 5):
        """
        Initialize the Snippet generator.

        Args:
            normalize_function (Callable): A function that takes a word and returns its stemmed/normalized version.
            remove_stopword_function (Callable): A function that takes a query string and returns a list of filtered tokens.
            number_of_words_on_each_side (int): Number of words to include to the left and right of a keyword.
        """
        self.number_of_words_on_each_side = number_of_words_on_each_side
        self.normalize = normalize_function
        self.remove_stopword = remove_stopword_function
        self.win_size = (2 * number_of_words_on_each_side) + 1

    def find_snippet(self, raw_doc: str, query: str) -> Tuple[str, List[str]]:
        """
        Main orchestrator for snippet generation.

        Parameters:
            raw_doc (str): The original document string.
            query (str): The user's search query string.

        Returns:
            final_snippet (str): The formatted snippet with '***' highlighting and '...' separators.
            not_exist_words (list): The list of words from the query that were not found in the document.
        """
        doc_tokens = raw_doc.split()
        normalized_cache = [self.normalize(w.strip(string.punctuation)) for w in doc_tokens]
        
        # remove_stopword_function in this project expects a token list.
        # Keep a fallback for custom implementations that may expect a raw string.
        query_tokens_raw = query.split()
        try:
            query_tokens = self.remove_stopword(query_tokens_raw)
        except Exception:
            query_tokens = self.remove_stopword(query)

        if isinstance(query_tokens, str):
            query_tokens = query_tokens.split()
        if not isinstance(query_tokens, list):
            query_tokens = query_tokens_raw

        query_tokens = [tok for tok in query_tokens if isinstance(tok, str) and tok]
        query_set = {self.normalize(q) for q in query_tokens}
        
        doc_normalized_set = set(normalized_cache)
        not_exist_words = [q for q in query_tokens if self.normalize(q) not in doc_normalized_set]
        
        windows = self._identify_best_windows(doc_tokens, normalized_cache, query_set)
        merged_windows = self._merge_windows(windows)
        final_snippet = self._create_snippet_text(doc_tokens, normalized_cache, merged_windows, query_set)
        
        return final_snippet, not_exist_words

    def _identify_best_windows(self, doc_tokens: list, normalized_cache: list, query_set: set) -> List[Tuple[int, int]]:
        """
        Uses a sliding window to score the 'density' of query matches.
        
        Parameters:
            doc_tokens (list): List of original words from the document.
            normalized_cache (list): List of the same words, but normalized/stemmed.
            query_set (set): Set of normalized query stems.

        Returns:
            list: A list of (start_index, end_index) for the best windows found.
        """
        windows = []
        doc_length = len(doc_tokens)
        
        for i, word in enumerate(normalized_cache):
            if word in query_set:
                start = max(0, i - self.number_of_words_on_each_side)
                end = min(doc_length, i + self.number_of_words_on_each_side + 1)
                windows.append((start, end))
                
        return windows

    def _merge_windows(self, windows: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        """
        Combines window ranges that overlap or touch.
        
        Parameters:
            windows (list): List of (start, end) index tuples.

        Returns:
            list: List of merged (start, end) index tuples.
        """
        if not windows:
            return []
            
        windows.sort(key=lambda x: x[0])
        merged = [windows[0]]
        
        for current in windows[1:]:
            last = merged[-1]
            if current[0] <= last[1]:
                merged[-1] = (last[0], max(last[1], current[1]))
            else:
                merged.append(current)
                
        return merged

    def _create_snippet_text(self, doc_tokens: list, normalized_cache: list, 
                             merged_windows: List[Tuple[int, int]], query_set: set) -> str:
        """
        Constructs the final formatted snippet string.
        
        Parameters:
            doc_tokens (list): Original document tokens.
            normalized_cache (list): Stemmed document tokens.
            merged_windows (list): Merged (start, end) indices.
            query_set (set): Normalized query stems.

        Returns:
            str: The final snippet with highlights and ellipses. 
                example: "The ***wizard*** went to ***Hogwarts.*** The ***wizard*** loved magic."

        """
        snippet_parts = []
        for start, end in merged_windows:
            part = []
            for i in range(start, end):
                original_word = doc_tokens[i]
                norm_word = normalized_cache[i]
                
                if norm_word in query_set:
                    part.append(f"***{original_word}***")
                else:
                    part.append(original_word)
            snippet_parts.append(" ".join(part))
            
        return " ... ".join(snippet_parts)
