import numpy as np
from app.embeddings.embedder import Embedder
import numpy as np
class Retriever:
    """
    Performs top-k retrieval from FAISS index.
    """

    def __init__(self, index_manager, top_k: int = 5):
        self.index_manager = index_manager
        self.top_k = top_k

    def retrieve(self, query_vector: np.ndarray) -> list:
        """
        Returns top-k chunks with score and metadata.
        Output: list of dicts
        {
            "chunk_id": str,
            "text": str,
            "filename": str,
            "page": int,
            "score": float
        }
        """
        print("[DEBUG] Index size =", self.index_manager.index.ntotal)
        D, I = self.index_manager.index.search(query_vector.astype("float32"), self.top_k)
        print("[DEBUG] shapes of D and I:", D.shape, I.shape)

        results = []
        for dist, idx in zip(D[0], I[0]):
            chunk = self.index_manager.metadata[idx]
            results.append({
                "chunk_id": chunk["chunk_id"],
                "text": chunk["text"],
                "filename": chunk["filename"],
                "page": chunk["page"],
                "score": float(1 / (1 + dist))  # similarity-like score
            })

        return results
    
    def retrieve_question(self, query: str):
        """
        Convenience wrapper for evaluation: embeds query + retrieves top-k chunks.
        """
        embedder = Embedder("sentence-transformers/all-MiniLM-L6-v2")  
        query_vec = np.array(embedder.embed([query]))
        return self.retrieve(query_vec)
