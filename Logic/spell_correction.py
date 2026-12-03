import pickle
import os
import re
import math
from collections import defaultdict

class SpellCorrection:
    def __init__(self, all_documents=None, load_path=None, save_path=None):
        self.max_tf = 1
        self.k_gram_index = defaultdict(set)
        
        if load_path and os.path.exists(load_path):
            self.load(load_path)
        elif all_documents is not None:
            self.all_k_gram_words, self.word_counter = self.k_gramming_and_counting(all_documents)
            self._build_k_gram_index()
            if save_path:
                self.save(save_path)
        else:
            self.all_k_gram_words = {}
            self.word_counter = {}

    def k_gram_word(self, word, k=2):
        padded_word = f"${word}$"
        k_grams = set()
        for i in range(len(padded_word) - k + 1):
            k_grams.add(padded_word[i:i+k])
        return k_grams

    def jaccard_score(self, first_set, second_set):
        intersection = len(first_set.intersection(second_set))
        union = len(first_set.union(second_set))
        if union == 0:
            return 0.0
        return intersection / union

    # Damerau-Levenshtein (OSA): supports transposition typos like adn -> and
    def edit_distance(self, str1, str2):
        m, n = len(str1), len(str2)
        if m == 0:
            return n
        if n == 0:
            return m

        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for i in range(m + 1):
            dp[i][0] = i
        for j in range(n + 1):
            dp[0][j] = j

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                cost = 0 if str1[i - 1] == str2[j - 1] else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # deletion
                    dp[i][j - 1] + 1,      # insertion
                    dp[i - 1][j - 1] + cost  # substitution
                )
                if (
                    i > 1 and j > 1 and
                    str1[i - 1] == str2[j - 2] and
                    str1[i - 2] == str2[j - 1]
                ):
                    dp[i][j] = min(dp[i][j], dp[i - 2][j - 2] + 1)
        return dp[m][n]

    def k_gramming_and_counting(self, all_documents):
        all_k_gram_words = {}
        word_counter = defaultdict(int)

        for doc in all_documents:
            words = re.findall(r'[a-zA-Z]+', doc)
            for w in words:
                clean_word = w.lower()
                word_counter[clean_word] += 1
                if clean_word not in all_k_gram_words:
                    all_k_gram_words[clean_word] = self.k_gram_word(clean_word)

        self.max_tf = max(word_counter.values()) if word_counter else 1
        return all_k_gram_words, dict(word_counter)
    
    def _build_k_gram_index(self):
        self.k_gram_index = defaultdict(set)
        for vocab_word, grams in self.all_k_gram_words.items():
            for gram in grams:
                self.k_gram_index[gram].add(vocab_word)

    def _is_subsequence(self, short_word, long_word):
        if len(short_word) > len(long_word):
            short_word, long_word = long_word, short_word
        i = 0
        for ch in long_word:
            if i < len(short_word) and short_word[i] == ch:
                i += 1
        return i == len(short_word)

    def save(self, path):
        data = {
            'all_k_gram_words': self.all_k_gram_words,
            'word_counter': self.word_counter,
            'max_tf': self.max_tf
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.all_k_gram_words = data['all_k_gram_words']
            self.word_counter = data['word_counter']
            self.max_tf = data.get('max_tf', 1)
        self._build_k_gram_index()

    def _candidate_scores(self, word):
        word = word.lower()
        word_k_grams = self.k_gram_word(word)
        candidate_words = set()
        for gram in word_k_grams:
            candidate_words.update(self.k_gram_index.get(gram, set()))
        if not candidate_words:
            candidate_words = set(self.all_k_gram_words.keys())

        scored_candidates = []
        for vocab_word in candidate_words:
            length_gap = abs(len(vocab_word) - len(word))
            if length_gap > 2:
                continue

            vocab_k_grams = self.all_k_gram_words[vocab_word]
            jaccard = self.jaccard_score(word_k_grams, vocab_k_grams)
            min_jaccard = 0.1 if len(word) > 4 else 0.0
            if jaccard < min_jaccard:
                continue

            ed_dist = self.edit_distance(word, vocab_word)
            if ed_dist > 2:
                continue

            max_len = max(len(word), len(vocab_word), 1)
            edit_similarity = 1.0 - (ed_dist / max_len)
            tf = self.word_counter.get(vocab_word, 0)
            normalized_tf = math.log1p(tf) / math.log1p(self.max_tf)
            first_char_bonus = 0.03 if word and vocab_word and word[0] == vocab_word[0] else 0.0
            last_char_bonus = 0.02 if word and vocab_word and word[-1] == vocab_word[-1] else 0.0
            same_length_bonus = 0.06 if len(word) == len(vocab_word) else 0.0
            length_penalty = 0.08 * length_gap
            transposition_bonus = 0.12 if (
                ed_dist == 1 and
                len(word) == len(vocab_word) and
                sorted(word) == sorted(vocab_word)
            ) else 0.0
            subsequence_bonus = 0.08 if (
                length_gap == 1 and
                len(vocab_word) > len(word) and
                self._is_subsequence(word, vocab_word)
            ) else 0.0

            score = (
                0.45 * jaccard +
                0.35 * edit_similarity +
                0.14 * normalized_tf +
                first_char_bonus +
                last_char_bonus +
                same_length_bonus -
                length_penalty +
                transposition_bonus +
                subsequence_bonus
            )
            if vocab_word == word:
                score += 0.08

            scored_candidates.append((score, vocab_word, ed_dist))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        return scored_candidates

    def find_nearest_words(self, word):
        scores = self._candidate_scores(word)
        return [item[1] for item in scores[:5]]

    def spell_check(self, query):
        words = query.split()
        corrected_words = []
        
        for w in words:
            clean_word_match = re.search(r'[a-zA-Z]+', w)
            if not clean_word_match:
                corrected_words.append(w)
                continue
            
            clean_word = clean_word_match.group(0).lower()
            if len(clean_word) <= 2:
                corrected_words.append(w)
                continue

            candidates = self._candidate_scores(clean_word)
            if not candidates:
                corrected_words.append(w)
                continue

            best_score, best_word, best_dist = candidates[0]
            chosen_word = clean_word

            if best_word == clean_word:
                if len(candidates) > 1:
                    second_score, second_word, second_dist = candidates[1]
                    clean_freq = self.word_counter.get(clean_word, 0)
                    second_freq = self.word_counter.get(second_word, 0)
                    if (
                        clean_freq <= 10 and
                        second_dist <= 2 and
                        (
                            second_score >= best_score + 0.12 or
                            (second_dist <= 1 and second_freq >= max(50, clean_freq * 20) and second_score >= best_score - 0.06) or
                            (
                                second_dist == 1 and
                                len(second_word) == len(clean_word) and
                                sorted(second_word) == sorted(clean_word) and
                                second_freq >= max(200, clean_freq * 100)
                            )
                        )
                    ):
                        chosen_word = second_word
            else:
                selected_score, selected_word, selected_dist = best_score, best_word, best_dist
                second_score = candidates[1][0] if len(candidates) > 1 else -1.0
                second_word = candidates[1][1] if len(candidates) > 1 else ""
                is_confident = (
                    selected_score >= 0.48 and
                    selected_dist <= 2 and
                    (best_score - second_score >= 0.02 or best_score >= 0.65)
                )
                if len(candidates) > 1:
                    best_freq = self.word_counter.get(selected_word, 0)
                    second_freq = self.word_counter.get(second_word, 0)
                    if second_score >= selected_score - 0.03 and second_freq >= max(50, best_freq * 20):
                        selected_word = second_word
                        selected_score = second_score
                        selected_dist = candidates[1][2]
                        is_confident = selected_score >= 0.48 and selected_dist <= 2
                if is_confident:
                    chosen_word = selected_word

            if chosen_word != clean_word:
                corrected_w = w.replace(clean_word_match.group(0), chosen_word, 1)
                
                if w.istitle():
                    corrected_w = corrected_w.title()
                elif w.isupper():
                    corrected_w = corrected_w.upper()
                    
                corrected_words.append(corrected_w)
            else:
                corrected_words.append(w)
                
        return " ".join(corrected_words)

