"""
retriever.py — Step 2 of the Vectorless RAG pipeline
Responsibility: Build a BM25 index from chunks, retrieve top-K chunks for a query.

BM25 (Best Match 25) is a ranking function used by search engines like Elasticsearch.
It scores each chunk based on:
  - TF  (Term Frequency):    how often query words appear in the chunk
  - IDF (Inverse Doc Freq):  how rare the word is across all chunks (rare = more important)
  - Length normalization:    prevents long chunks from scoring higher just by being longer

We use the 'rank_bm25' library which gives us BM25Okapi — the standard variant.
"""

from rank_bm25 import BM25Okapi         # pip install rank-bm25
from typing import List, Tuple


class BM25Retriever:
    """
    A self-contained retriever that:
    1. Accepts a list of text chunks and builds a BM25 index (.index())
    2. Takes a query string and returns top-K chunks (.retrieve())

    Attributes:
        bm25   : BM25Okapi object (None until index() is called)
        chunks : the original text chunks (stored so we can return them by index)
    """

    def __init__(self):
        self.bm25 = None        # not indexed yet
        self.chunks: List[str] = []

    def index(self, chunks: List[str]) -> None:
        """
        Build the BM25 index from a list of text chunks.

        BM25Okapi expects a list of token lists, not raw strings.
        So we tokenize first: each chunk is lowercased and split on whitespace.

        Example:
            chunks = ["The cat sat", "Dogs run fast"]
            tokenized = [["the", "cat", "sat"], ["dogs", "run", "fast"]]

        BM25Okapi then precomputes TF and IDF scores for every term
        across all chunks. This is the "indexing" phase.

        Args:
            chunks: list of text chunks from chunker.chunk_text()
        """
        self.chunks = chunks
        tokenized = [
            chunk.lower().split()       # lowercase + whitespace split (simple tokenizer)
            for chunk in chunks
        ]
        self.bm25 = BM25Okapi(tokenized)    # builds the BM25 index internally

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Given a query string, return the top-K most relevant chunks.

        How it works:
        1. Tokenize the query the same way we tokenized chunks (lowercase + split)
        2. bm25.get_scores() computes a BM25 score for EVERY chunk
        3. Sort chunk indices by score descending
        4. Return the top-K (chunk_text, score) pairs

        Args:
            query : user's question as a plain string
            top_k : how many chunks to return (default 3)
        Returns:
            List of (chunk_text, bm25_score) tuples, sorted best-first
        """
        if self.bm25 is None:
            raise ValueError("No index built yet. Call .index(chunks) first.")

        # Tokenize the query the same way chunks were tokenized
        query_tokens = query.lower().split()

        # get_scores() returns a numpy array of shape (num_chunks,)
        # Each value is the BM25 score of that chunk for the query
        scores = self.bm25.get_scores(query_tokens)

        # Sort all chunk indices by their score, highest first
        # range(len(scores)) gives [0, 1, 2, ..., N-1]
        # key=lambda i: scores[i] uses each score as the sort key
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True            # highest score first
        )[:top_k]                   # slice to get only top-K

        # Build the output: pair each chunk with its BM25 score
        results = [
            (self.chunks[i], round(float(scores[i]), 4))
            for i in top_indices
        ]
        return results