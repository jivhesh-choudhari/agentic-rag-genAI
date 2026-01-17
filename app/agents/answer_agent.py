class AnswerAgent:
    """
    Synthesizes final answer grounded in retrieved chunks.
    Checks for evidence, prevents hallucinations.
    """

    def __init__(self, llm=None):
        self.llm = llm

    def generate_answer(self, query: str, retrieved_chunks: list) -> dict:
        """
        Returns:
        {
            "answer": "...",
            "citations": [...],
            "confidence": float
        }
        """
        # TODO: implement synthesis + evidence checking
        return {
            "answer": "",
            "citations": [],
            "confidence": 0.0
        }
