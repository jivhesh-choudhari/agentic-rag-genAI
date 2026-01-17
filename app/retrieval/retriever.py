class Retriever:
    """
    Dense (vector) retriever using IndexManager.
    """

    def __init__(self, index_manager, top_k: int):
        self.index_manager = index_manager
        self.top_k = top_k

    def retrieve(self, query_embedding: list) -> list:
        """
        Returns top-k retrieved chunks with metadata.
        """
        return self.index_manager.search(query_embedding, self.top_k)
