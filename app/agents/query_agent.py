class QueryAgent:
    """
    Agentic step: rewrite or expand user query to improve retrieval.
    """

    def __init__(self, llm=None):
        self.llm = llm  # optional

    def rewrite(self, query: str) -> str:
        """
        Improve query using rules or LLM.
        """
        # TODO: implement heuristic or LLM-based rewrite
        return query
