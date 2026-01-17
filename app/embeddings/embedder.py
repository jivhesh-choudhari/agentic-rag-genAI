from sentence_transformers import SentenceTransformer

class Embedder:
    """
    Embeds text using a transformer model.
    """

    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list) -> list:
        """
        texts: list of strings
        returns list of embedding vectors
        """
        return self.model.encode(texts, convert_to_numpy=True).tolist()
