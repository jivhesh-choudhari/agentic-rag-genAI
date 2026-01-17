class AnswerAgent:
    """
    Combines retrieved chunks to produce grounded answer.
    """

    def generate_answer(self, query: str, retrieved_chunks: list) -> dict:
        """
        Very simple baseline:
        - Concatenate top chunks
        - Provide citations
        """
        if not retrieved_chunks:
            return {
                "answer": "No relevant information found.",
                "citations": [],
                "confidence": 0.0
            }

        answer_text = " ".join([c["text"] for c in retrieved_chunks])
        citations = [f"{c['filename']}:{c['page']}" for c in retrieved_chunks]

        # Confidence: average similarity score
        confidence = sum(c["score"] for c in retrieved_chunks) / len(retrieved_chunks)

        return {
            "answer": answer_text,
            "citations": citations,
            "confidence": round(confidence, 3)
        }
