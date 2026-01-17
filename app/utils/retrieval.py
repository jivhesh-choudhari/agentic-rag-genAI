import numpy as np
from app.embeddings.embedder import Embedder
from app.embeddings.index_manager import IndexManager
from app.retrieval.retriever import Retriever

_index_manager = None
_retriever = None
_embedder = None

def setup_retrieval(index_dir: str, embed_model: str, top_k: int):
    """Initializes global retrieval components once."""
    global _index_manager, _retriever, _embedder

    _index_manager = IndexManager(index_dir)
    _index_manager.load()

    _embedder = Embedder(embed_model)

    _retriever = Retriever(_index_manager, top_k)


def retrieve_top_k(query: str):
    """Retrieves top-K chunks using your existing Retriever."""
    global _retriever, _embedder

    query_vec = np.array(_embedder.embed([query]))
    return _retriever.retrieve(query_vec)
