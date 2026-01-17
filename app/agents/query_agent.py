from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

class QueryRewriteOutput(BaseModel):
    rewritten_query: str = Field(..., description="Rephrased, clean, improved query.")

class QueryRewriteAgent:
    def __init__(self, model="gpt-4o-mini", temperature=0.1):
        self.llm = ChatOpenAI(model=model, temperature=temperature).with_structured_output(QueryRewriteOutput)

    def run(self, question: str):
        prompt = f"""

            You are a query rewriting assistant for a PDF-based RAG system.
            Improve the user's query ONLY if necessary by:
            - fixing grammar,
            - making intent explicit,
            - expanding acronyms.

            DO NOT add new information.
            DO NOT hallucinate.
            DO NOT change meaning.

            Return only the improved query.

            User Query:
            {question}
        """
        return self.llm.invoke(prompt)
