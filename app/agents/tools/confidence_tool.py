from typing import List

def derive_confidence(llm_confidence: float, retrieved_chunks: List[dict], alpha: float = 0.7) -> float:
    """
    Compute a grounded confidence score for the answer.

    Args:
        llm_confidence (float): LLM's own confidence (0-1)
        retrieved_chunks (list of dict): Each chunk should have a 'score' key (similarity)
        alpha (float): Weight of LLM confidence. Beta = 1 - alpha

    Returns:
        float: Final confidence score (0-1)
    """

    if not retrieved_chunks:
        # No evidence → very low confidence
        return 0.0

    # Use maximum similarity score as the evidence strength
    max_score = max(c.get("score", 0) for c in retrieved_chunks)

    beta = 1 - alpha
    final_confidence = alpha * llm_confidence + beta * max_score

    # Clamp to 0-1
    return round(min(max(final_confidence, 0.0), 1.0), 3)
