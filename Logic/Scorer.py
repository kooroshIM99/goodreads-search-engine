import math
from collections import Counter

class Scorer:
    """
    Scorer class responsible for applying Information Retrieval mathematical models 
    (such as Vector Space Model, Okapi BM25, and Language Models) to rank documents 
    against a given query using a specific field's inverted index.
    """
    
    def __init__(self, index, number_of_documents):
        """
        Initializes the scorer.
        
        Args:
            index (dict): The inverted index for a specific field.
            number_of_documents (int): Total number of documents in the collection (N).
        """
        self.index = index
        self.idf = {}
        self.N = max(int(number_of_documents), 1)
        self._collection_frequencies = None
        self._collection_length = None

    def get_list_of_documents(self, query):
        """
        Retrieves a unique list of document IDs that contain at least one of the query terms.
        """
        docs = set()
        for term in query:
            if term in self.index:
                docs.update(self.index[term].keys())
        return list(docs)

    def get_idf(self, term):
        r"""
        Calculates the Inverse Document Frequency (IDF) factor for a term using the standard formula: 
        $IDF = \log_{10}(N / DF)$
        """
        if term not in self.idf:
            df = len(self.index.get(term, {}))
            self.idf[term] = math.log10(self.N / df) if df > 0 else 0.0
        return self.idf[term]

    def get_query_tfs(self, query):
        """
        Computes the Term Frequency (TF) for each word present in the query.
        """
        return dict(Counter(query))

    def compute_scores_with_vector_space_model(self, query, method):
        """
        Scores documents based on the Vector Space Model using SMART notation.
        
        Args:
            query (list): Tokens representing the search query.
            method (str): Weighting scheme (e.g., 'lnc.ltc' where the first part refers to the document 
                          and the second to the query).
            
        Returns:
            dict: A dictionary mapped as {document_id: score}
        """
        # Split document and query weighting schemes
        doc_method, query_method = method.split('.')
        query_tfs = self.get_query_tfs(query)
        relevant_docs = self.get_list_of_documents(query)
        scores = {}

        # 1. Compute weight vectors for the query
        query_weights = {}
        for term, tf in query_tfs.items():
            # Apply TF transformation
            w_tf = self._apply_tf(tf, query_method[0])
            # Apply IDF transformation ('t' indicates IDF scaling, 'n' indicates constant 1.0)
            w_idf = self.get_idf(term) if query_method[1] == 't' else 1.0
            query_weights[term] = w_tf * w_idf

        # Apply Cosine Normalization to the query vector if the third character is 'c'
        if query_method[2] == 'c':
            query_weights = self._cosine_normalize(query_weights)

        # 2. Compute the dot product scores between document and query vectors
        for doc_id in relevant_docs:
            scores[doc_id] = self.get_vector_space_model_score(
                query, query_weights, doc_id, doc_method, query_method
            )
            
        return scores

    def get_vector_space_model_score(self, query, query_weights, document_id, document_method, query_method):
        """
        Calculates the specific VSM score for a single document.
        The final score is the dot product of the query vector and the document vector.
        """
        score = 0.0
        doc_weights = {}
        
        # Extract and transform document weights for terms overlapping with the query
        for term in set(query):
            if term in self.index and document_id in self.index[term]:
                tf = self.index[term][document_id]
                w_tf = self._apply_tf(tf, document_method[0])
                w_idf = self.get_idf(term) if document_method[1] == 't' else 1.0
                doc_weights[term] = w_tf * w_idf

        # Apply Cosine Normalization to the document vector
        if document_method[2] == 'c':
            doc_weights = self._cosine_normalize(doc_weights)

        # Compute the dot product
        for term in query_weights:
            if term in doc_weights:
                score += query_weights[term] * doc_weights[term]

        return score

    def compute_socres_with_okapi_bm25(self, query, average_document_field_length, document_lengths):
        """
        Scores all relevant documents utilizing the robust Okapi BM25 ranking function.
        """
        scores = {}
        relevant_docs = self.get_list_of_documents(query)
        for doc_id in relevant_docs:
            scores[doc_id] = self.get_okapi_bm25_score(
                query, doc_id, average_document_field_length, document_lengths
            )
        return scores

    def get_okapi_bm25_score(self, query, document_id, average_document_field_length, document_lengths):
        r"""
        Computes the precise BM25 formula for a single document.
        Calibrated parameters used: k1 = 1.2, b = 0.75.
        """
        k1 = 1.2
        b = 0.75
        score = 0.0
        
        # Retrieve the current document's length
        doc_len = document_lengths.get(document_id, average_document_field_length)
        if doc_len == 0:
            doc_len = 1
            
        for term in query:
            if term in self.index and document_id in self.index[term]:
                tf = self.index[term][document_id]
                df = len(self.index[term])
                
                # IDF computation tailored for BM25 (using +1.0 to strictly prevent negative IDFs)
                # $IDF = \log_{10}(\frac{N - df + 0.5}{df + 0.5} + 1)$
                idf = math.log10((self.N - df + 0.5) / (df + 0.5) + 1.0)
                
                # TF normalization component factoring in document length
                # $\frac{TF \times (k1 + 1)}{TF + k1 \times (1 - b + b \times \frac{doc\_len}{avg\_len})}$
                length_norm = 1 - b + b * (doc_len / average_document_field_length)
                tf_part = (tf * (k1 + 1)) / (tf + k1 * length_norm)
                
                score += idf * tf_part
                
        return score

    def compute_scores_with_unigram_model(self, query, smoothing_method, document_lengths=None, alpha=0.5, lamda=0.5):
        """
        Scores documents using the Unigram Language Model.
        This model evaluates the probability of a document's language model generating the search query.
        """
        self._prepare_collection_stats()
        scores = {}
        
        relevant_docs = self.get_list_of_documents(query)
        for doc_id in relevant_docs:
            scores[doc_id] = self.compute_score_with_unigram_model(
                query, doc_id, smoothing_method, document_lengths, alpha, lamda
            )
        return scores

    def compute_score_with_unigram_model(self, query, document_id, smoothing_method, document_lengths, alpha, lamda):
        """
        Calculates the probability of generating the query from the document leveraging Smoothing.
        Smoothing assigns non-zero probabilities to missing terms to prevent the entire query probability from collapsing to zero.
        """
        score = 0.0
        doc_len = document_lengths.get(document_id, 1) if document_lengths else 1
        
        method = (smoothing_method or "mixture").lower()
        if method == "bayes":
            method = "bayesian"

        for term in query:
            tf = self.index.get(term, {}).get(document_id, 0)
            
            # Probability of generating the term from the entire collection (Background Model)
            cf = self._collection_frequencies.get(term, 0)
            p_collection = cf / self._collection_length if self._collection_length > 0 else 0
            
            p_term_doc = 0.0
            
            # Jelinek-Mercer Smoothing (linear interpolation of document and collection models)
            # $P = (1 - \lambda) \times P_{doc} + \lambda \times P_{collection}$
            if method == "mixture":
                p_term_doc = (1 - lamda) * (tf / doc_len) + lamda * p_collection
                
            # Dirichlet Prior Smoothing
            # $P = \frac{TF + \alpha \times P_{collection}}{doc\_length + \alpha}$
            elif method == "bayesian":
                p_term_doc = (tf + alpha * p_collection) / (doc_len + alpha)
            elif method == "naive":
                p_term_doc = tf / doc_len if doc_len > 0 else 0.0
                
            # Summing the logarithms of probabilities to prevent arithmetic underflow
            if p_term_doc > 0:
                score += math.log10(p_term_doc)
                
        return score

    def _apply_tf(self, tf, mode):
        r"""
        Applies term frequency dampening according to SMART notation.
        'n' Mode: Natural TF scaling ($TF$).
        'l' Mode: Logarithmic TF scaling ($1 + \log_{10}(TF)$).
        """
        if tf == 0:
            return 0.0
        if mode == 'n':
            return float(tf)
        elif mode == 'l':
            return 1 + math.log10(tf)
        return float(tf)

    def _cosine_normalize(self, weights_dict):
        r"""
        Applies cosine normalization to neutralize the bias imparted by varying document lengths.
        Divides the weight vector by its Euclidean length (norm).
        """
        norm = math.sqrt(sum(w * w for w in weights_dict.values()))
        if norm == 0:
            return weights_dict
        return {term: w / norm for term, w in weights_dict.items()}

    def _prepare_collection_stats(self):
        """
        Precomputes required corpus-level statistics, essential for generative Language Models.
        """
        if self._collection_frequencies is not None:
            return
            
        self._collection_frequencies = {}
        self._collection_length = 0
        for term, postings in self.index.items():
            term_cf = sum(postings.values())
            self._collection_frequencies[term] = term_cf
            self._collection_length += term_cf
