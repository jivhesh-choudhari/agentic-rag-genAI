from pydantic import BaseModel, Field
from typing import List


class AnswerAgentOutput(BaseModel):
    answer: str = Field(..., description="Generated answer or message.")
    citations: List[str] = Field(default_factory=list, description="List of citations extracted from prompts.")
    mode: str = Field(..., description="One of: 'answer', 'clarification', 'refusal'. Decided by the agent.")
    confidence: float = Field(..., description="Confidence score between 0 and 1.")


class QualityAgentOutput(BaseModel):
    is_good: bool = Field(..., description="Whether the answer adequately answers the question.")
    issues: List[str] = Field(default_factory=list, description="Problems found in the answer.")
    needs_rerun: bool = Field(..., description="If true, pipeline should regenerate answer.")
