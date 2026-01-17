from langchain_openai import ChatOpenAI
from agents.schemas import QualityAgentOutput

class QualityAgent:
    def __init__(self, model="gpt-4o-mini", temperature=0.0):
        self.llm = ChatOpenAI(model=model, temperature=temperature).with_structured_output(QualityAgentOutput)

    def run(self, question: str, answer: str):
        prompt = f"""
            You evaluate whether the answer truly answers the user's question.

            Check:
            - Does the answer address the question?
            - Is it relevant?
            - Is it hallucinated?
            - Are citations appropriate?

            
            Return:
            - is_good = true if the answer correctly addresses the question
            - issues = list of all flaws if found 
            - needs_rerun = If the answer is inadequate or unrelated then true.

            User Question:
            {question}

            Answer:
            {answer}
        """
        result: QualityAgentOutput = self.llm.invoke(prompt)
        return result
