class Embedder:
    """
    Wraps the embedding model (API or local model).
    """

    def __init__(self, model_name: str):
        self.model_name = model_name
        # TODO: Load model

    def embed(self, text: str) -> list:
        """
        Convert text to embedding vector (list of floats).
        """
        # TODO: implement embedding call
        return []
