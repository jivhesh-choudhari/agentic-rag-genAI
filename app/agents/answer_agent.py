from langchain_openai import ChatOpenAI
from .tools.confidence_tool import derive_confidence
from .schemas import AnswerAgentOutput

class AnswerAgent:
    def __init__(self, model="gpt-4o-mini", temperature=0.2):
        self.llm = ChatOpenAI(model=model, temperature=temperature).with_structured_output(AnswerAgentOutput)

    def run(self, question: str, retrieved_chunks: list):
        # Build context string for LLM
        context = "\n\n".join(
            [f"Chunk {c['chunk_id']} (score {c['score']}): {c['text']}" for c in retrieved_chunks]
        )

        # Build citations from retrieved chunks
        citations = [f"{c['filename']}:{c['page']}" for c in retrieved_chunks]

        prompt = f"""
        You are a grounded answer-generation agent.
        For each answer provide the citations from which the information was drawn in the format [filename:page].
        If you cannot find a good answer based on the evidence, respond with a refusal.
        RULES:
        1. If evidence is strong → mode="answer"
        2. If evidence is weak → mode="refusal"
        3. If question unclear → mode="clarification"
        4. Use only provided evidence.
        5. Confidence between 0 and 1.

        User Question:
        {question}

        Retrieved Evidence:
        {context}

        Available Citations:
        {citations}
        """

        result: AnswerAgentOutput = self.llm.invoke(prompt)
        
        final_confidence = derive_confidence(
            llm_confidence=result.confidence,
            retrieved_chunks=retrieved_chunks,
            alpha=0.7
        )

        # Replace LLM confidence with grounded confidence
        result.confidence = final_confidence
        return result
