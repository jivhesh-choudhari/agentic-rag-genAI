import faiss
import os
import json

class IndexManager:
    """
    Manages FAISS index + metadata.
    """

    def __init__(self, index_dir: str, dim: int = 384):
        self.index_dir = index_dir
        self.index_file = os.path.join(index_dir, "faiss.index")
        self.meta_file = os.path.join(index_dir, "metadata.json")

        os.makedirs(index_dir, exist_ok=True)

        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)
        self.metadata = []
        print(f"[DEBUG] Index Manager generated for dir: {index_dir}")
        

    def add(self, vectors: list, chunk_metadata: list):
        import numpy as np

        vectors_np = np.array(vectors).astype("float32")
        self.index.add(vectors_np)
        self.metadata.extend(chunk_metadata)
        print(f"[DEBUG] Added {len(vectors)} vectors to index")
        

    def save(self):
        faiss.write_index(self.index, self.index_file)

        with open(self.meta_file, "w") as f:
            json.dump(self.metadata, f, indent=2)
        print(f"[DEBUG] Index and metadata saved to {self.index_dir}")

    def load(self):
        if os.path.exists(self.index_file):
            self.index = faiss.read_index(self.index_file)
            print(f"[DEBUG] FAISS index loaded from {self.index_file}")

        if os.path.exists(self.meta_file):
            with open(self.meta_file, "r") as f:
                self.metadata = json.load(f)
            print(f"[DEBUG] Metadata loaded from {self.meta_file}")
