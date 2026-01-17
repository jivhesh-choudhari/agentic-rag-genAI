from langchain_openai import ChatOpenAI
from agents.schemas import AnswerAgentOutput

class AnswerAgent:
    def __init__(self, model="gpt-4o-mini", temperature=0.2):
        self.llm = ChatOpenAI(model=model, temperature=temperature).with_structured_output(AnswerAgentOutput)

    def run(self, question: str, retrieved_chunks: list):
        context = "\n\n".join(
            [f"Chunk {c['id']} (score {c['score']}): {c['text']}" for c in retrieved_chunks]
        )
        citations = [c["citation"] for c in retrieved_chunks]

        prompt = f"""
            You are a grounded answer-generation agent.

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
        return result
