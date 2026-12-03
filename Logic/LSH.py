import numpy as np
import itertools
import random
import json
from collections import defaultdict

class MinHashLSH:
    def __init__(self, documents, num_hashes):
        """
        Initialize the MinHashLSH

        Parameters
        ----------
        documents : list of str
            The input documents for similarity analysis.
        num_hashes : int
            Number of hashes for mini-hashing.
        """
        self.documents = documents
        self.num_hashes = num_hashes
        # A large prime number for hash functions
        self.prime = 4294967311  
        
        # Pre-generate hash functions for efficiency. 
        # Each hash function is of the form: (a * x + b) % prime
        self.hash_params = []
        for _ in range(self.num_hashes):
            a = random.randint(1, self.prime - 1)
            b = random.randint(0, self.prime - 1)
            self.hash_params.append((a, b))

    def shingle_document(self, document, k=2):
        """
        Convert a document into a set of shingles.
        This version handles documents that are lists of tokens.

        Parameters
        ----------
        document : list of str
            The input document, tokenized into a list of words.
        k : int
            The size of each shingle (number of words).

        Returns
        ----------
        set
            A set of shingles, where each shingle is a tuple of words.
        """
        shingles = set()
        # Handle cases where document might be None, not a list, or too short
        if not isinstance(document, list) or len(document) < k:
            return shingles
        
        for i in range(len(document) - k + 1):
            # Create a tuple from the list slice to make it hashable
            shingle_tuple = tuple(document[i:i+k])
            shingles.add(shingle_tuple)
            
        return shingles


    def build_characteristic_matrix(self):
        """
        Build the characteristic matrix representing the presence of shingles in documents.
        
        NOTE: This is a textbook implementation for educational purposes. 
        It is extremely memory-intensive and NOT recommended for large datasets.
        Our min_hash_signature function will NOT use this method for performance reasons.

        Returns
        ----------
        numpy.ndarray
            The binary characteristic matrix.
        """
        #TODO
        all_shingles = set()
        doc_shingles_list = [self.shingle_document(doc) for doc in self.documents]
        for shingles in doc_shingles_list:
            all_shingles.update(shingles)
        
        sorted_shingles = sorted(list(all_shingles))
        shingle_to_idx = {shingle: i for i, shingle in enumerate(sorted_shingles)}
        
        num_docs = len(self.documents)
        num_unique_shingles = len(sorted_shingles)
        
        char_matrix = np.zeros((num_unique_shingles, num_docs), dtype=int)
        
        for doc_idx, doc_shingles in enumerate(doc_shingles_list):
            for shingle in doc_shingles:
                shingle_idx = shingle_to_idx[shingle]
                char_matrix[shingle_idx, doc_idx] = 1
                
        return char_matrix

    def min_hash_signature(self):
        """
        Perform Min-Hashing to generate hash signatures for documents.
        This is an EFFICIENT implementation that avoids creating the characteristic matrix.
        It simulates the row permutations using a family of hash functions.

        Returns
        ----------
        numpy.ndarray
            The Min-Hash signatures matrix of shape (num_hashes, num_documents).
        """
        #TODO
        print("Generating all shingles...")
        all_shingles = set()
        doc_shingles_list = [self.shingle_document(doc) for doc in self.documents]
        for shingles in doc_shingles_list:
            all_shingles.update(shingles)
        
        # Create a mapping from each unique shingle to an integer ID
        shingle_to_idx = {shingle: i for i, shingle in enumerate(list(all_shingles))}
        num_docs = len(self.documents)

        # Initialize signature matrix with infinity
        signatures = np.full((self.num_hashes, num_docs), np.inf)

        print("Computing MinHash signatures...")
        # For each document, find the minimum hash value for each hash function
        for doc_idx, doc_shingles in enumerate(doc_shingles_list):
            # Get integer IDs for shingles present in this document
            shingle_indices = [shingle_to_idx[s] for s in doc_shingles]
            
            for hash_idx in range(self.num_hashes):
                a, b = self.hash_params[hash_idx]
                min_hash_val = np.inf
                
                # Apply the hash function to each shingle ID and find the minimum
                for shingle_idx in shingle_indices:
                    hash_val = (a * shingle_idx + b) % self.prime
                    if hash_val < min_hash_val:
                        min_hash_val = hash_val
                
                signatures[hash_idx, doc_idx] = min_hash_val

        return signatures.astype(int)


    def lsh_buckets(self, signature, bands=10, rows_per_band=10):
        """
        Group documents into Locality-Sensitive Hashing (LSH) buckets based on Min-Hash signatures.

        Parameters
        ----------
        signature : numpy.ndarray
            Min-Hash signatures for documents.
        bands : int
            Number of bands for LSH.
        rows_per_band : int
            Number of rows per band.

        Returns
        ----------
        dict
            A dictionary mapping bucket IDs to lists of document indices.
        """
        #TODO
        # Use defaultdict to easily append to lists
        buckets = defaultdict(list)
        num_docs = signature.shape[1]

        for b in range(bands):
            start_row = b * rows_per_band
            end_row = start_row + rows_per_band
            
            # Ensure the band does not exceed the number of hashes
            if start_row >= self.num_hashes:
                break

            for doc_idx in range(num_docs):
                # Extract the portion of the signature for the current band
                band = tuple(signature[start_row:end_row, doc_idx])
                
                # Hash the band vector to create a bucket ID. 
                # We include the band number 'b' to ensure that identical band vectors 
                # from different bands do not collide into the same bucket.
                bucket_key = (b, hash(band))
                
                buckets[bucket_key].append(doc_idx)
        
        # Filter out buckets with only one document, as they are not near-duplicates
        candidate_buckets = {k: v for k, v in buckets.items() if len(v) > 1}
        return candidate_buckets


    def perform_lsh(self, bands=25):
        """
        Perform the entire Locality-Sensitive Hashing (LSH) process.

        Parameters
        ----------
        bands : int
            Number of bands to use in LSH.

        Returns
        ----------
        dict
            A dictionary mapping bucket IDs to lists of document indices (candidate pairs).
        """
        if self.num_hashes % bands != 0:
            raise ValueError("Number of hashes must be divisible by the number of bands.")
        
        rows_per_band = self.num_hashes // bands
        print(f"LSH configuration: {bands} bands, {rows_per_band} rows per band.")
        
        signature = self.min_hash_signature()
        print("Grouping documents into buckets...")
        ans = self.lsh_buckets(signature, bands, rows_per_band)
        return ans

    def jaccard_score(self, first_set, second_set):
        """
        Calculate jaccard score for two sets.

        Parameters
        ----------
        first_set : set
            Set of first shingled document.
        second_set : set
            Set of second shingled document.

        Returns
        ----------
        float
            Jaccard score.
        """
        #TODO
        intersection = len(first_set.intersection(second_set))
        union = len(first_set.union(second_set))
        
        # Avoid division by zero
        if union == 0:
            return 0.0
            
        return intersection / union

    def jaccard_similarity_test(self, buckets, all_documents):
        """
        Test your near duplicate detection code based on jaccard similarity.

        Parameters
        ----------
        buckets : dict
            A dictionary mapping bucket IDs to lists of document indices.
        all_documents : list
            The input documents for similarity analysis.
        """
        correct_near_duplicates = 0
        all_near_duplicates = 0

        for bucket_id in buckets.keys():
            docs_in_this_bucket = buckets[bucket_id]
            unique_doc_ids = set(docs_in_this_bucket)
            if len(unique_doc_ids) > 1:
                combinations = list(itertools.combinations(unique_doc_ids, 2))
                for comb in combinations:
                    all_near_duplicates += 1

                    first_doc_id = comb[0]
                    second_doc_id = comb[1]

                    first_shingled_doc = self.shingle_document(all_documents[first_doc_id], 2)
                    second_shingled_doc = self.shingle_document(all_documents[second_doc_id], 2)

                    near_duplicated_jaccard_score = self.jaccard_score(first_shingled_doc, second_shingled_doc)
                    current_score = 0

                    for _ in range(5):
                        random_doc_id = first_doc_id
                        while random_doc_id == first_doc_id or random_doc_id == second_doc_id:
                            random_doc_id = random.randint(0, len(all_documents) - 1)
                        random_shingled_doc = self.shingle_document(all_documents[random_doc_id], 2)

                        random_jaccard_score = self.jaccard_score(first_shingled_doc, random_shingled_doc)

                        if near_duplicated_jaccard_score > random_jaccard_score:
                            current_score += 1

                    if current_score == 5:
                        correct_near_duplicates += 1

        if all_near_duplicates == 0:
            print("No candidate pairs found to test.")
            return

        # a good score is around 0.8
        print("your final score in near duplicate detection:", correct_near_duplicates / all_near_duplicates)



def main():
    #TODO perform tests
    # --- Step 1: Load your preprocessed data ---
    print("Loading preprocessed.json...")
    with open('preprocessed.json', 'r', encoding='utf-8') as f:
        data = json.load(f)

    # --- Step 2: Prepare the documents for LSH ---
    # We need a list of strings (descriptions) and a way to map back to the original book data
    documents = [book.get('description', '') for book in data]
    
    # --- Step 3: Configure and run LSH ---
    # The number of hashes should be a multiple of the number of bands.
    # A common choice is 100 or 200 hashes.
    num_hashes = 100
    bands = 25 # (100 hashes / 25 bands = 4 rows per band)
    
    print(f"Starting LSH with {num_hashes} hashes...")
    lsh = MinHashLSH(documents, num_hashes)
    
    # Get candidate pairs
    candidate_buckets = lsh.perform_lsh(bands=bands)
    
    print(f"\nFound {len(candidate_buckets)} buckets with potential duplicates.")
    
    # --- Optional: Run the similarity test ---
    # This is for evaluation, not for the final deduplication logic.
    # lsh.jaccard_similarity_test(candidate_buckets, documents)

    # --- Step 4: Process the results to find actual duplicates ---
    # The output of LSH are CANDIDATES. We must verify them.
    
    # A set to keep track of document indices to remove
    docs_to_remove = set()
    # A set to avoid re-calculating pairs (e.g., (1,2) is the same as (2,1))
    processed_pairs = set()
    
    similarity_threshold = 0.8 # You can tune this value
    
    print(f"\nVerifying candidate pairs with Jaccard similarity > {similarity_threshold}...")
    
    for bucket in candidate_buckets.values():
        # Find all unique pairs of documents within this bucket
        for doc_id1, doc_id2 in itertools.combinations(bucket, 2):
            # Sort the pair to make the key canonical (e.g., (1,2) not (2,1))
            pair = tuple(sorted((doc_id1, doc_id2)))
            
            if pair in processed_pairs:
                continue
            
            processed_pairs.add(pair)
            
            set1 = lsh.shingle_document(documents[doc_id1])
            set2 = lsh.shingle_document(documents[doc_id2])
            
            score = lsh.jaccard_score(set1, set2)
            
            if score >= similarity_threshold:
                print(f"Found near-duplicates: Doc {doc_id1} and Doc {doc_id2} with score {score:.2f}")
                # Decide which one to remove. Here, we just keep the one with the lower index.
                docs_to_remove.add(doc_id2)

    print(f"\nIdentified {len(docs_to_remove)} documents to remove.")

    # --- Step 5: Create the new, deduplicated dataset ---
    cleaned_data = []
    for i, book in enumerate(data):
        if i not in docs_to_remove:
            cleaned_data.append(book)

    print(f"Original dataset size: {len(data)}")
    print(f"Cleaned dataset size: {len(cleaned_data)}")

    # Save the cleaned data to a new file
    with open('preprocessed_deduplicated.json', 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=4)
        
    print("\nSaved deduplicated data to preprocessed_deduplicated.json")


if __name__ == '__main__':
    main()
