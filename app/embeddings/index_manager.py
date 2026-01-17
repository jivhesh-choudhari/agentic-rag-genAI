class IndexManager:
    """
    Manages FAISS/Chroma index: save, load, add embeddings, search.
    """

    def __init__(self, index_path: str):
        self.index_path = index_path
        self.index = None  # TODO: load/create index

    def add(self, vectors: list, metadata: list):
        """
        Add embeddings + metadata to vector store.
        """
        # TODO
        pass

    def search(self, query_vector: list, top_k: int) -> list:
        """
        Returns:
        [
            {"text": "...", "score": 0.83, "filename": "...", "page": 2}
        ]
        """
        # TODO
        return []

    def save(self):
        """Save index to disk."""
        # TODO
        pass

    def load(self):
        """Load existing index from disk."""
        # TODO
        pass
