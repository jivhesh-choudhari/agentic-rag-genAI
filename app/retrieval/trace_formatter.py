# Depricated

class TraceFormatter:
    """
    Formats retrieval metadata for transparent traces.
    """

    @staticmethod
    def format(chunks: list) -> list:
        """
        Returns only essential info for UI/logging.
        """
        traces = []
        for c in chunks:
            traces.append({
                "filename": c["filename"],
                "page": c["page"],
                "chunk_id": c["chunk_id"],
                "score": round(c["score"], 3)
            })
        return traces
