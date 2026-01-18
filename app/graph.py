from langgraph.graph import StateGraph, END
from .agents.query_agent import QueryRewriteAgent
from .agents.answer_agent import AnswerAgent
from .agents.quality_agent import QualityAgent
from .utils.retrieval import retrieve_top_k  


# ---------- STATE ----------
class RAGState(dict):
    question: str
    rewritten_query: str
    retrieved_chunks: list
    answer: str
    citations: list
    mode: str
    confidence: float
    needs_rerun: bool


# ---------- AGENTS ----------
query_agent = QueryRewriteAgent()
answer_agent = AnswerAgent()
quality_agent = QualityAgent()


# ---------- NODES ----------
def rewrite_node(state: RAGState):
    print("\n[DEBUG] --- REWRITE NODE ---")
    print(f"[DEBUG] Input Question: {state['question']}")

    result = query_agent.run(state["question"])
    state["rewritten_query"] = result.rewritten_query

    print(f"[DEBUG] Rewritten Query: {state['rewritten_query']}")
    return state


def retrieval_node(state: RAGState):
    print("\n[DEBUG] --- RETRIEVAL NODE ---")
    rq = state["rewritten_query"]
    print(f"[DEBUG] Running retrieval for: {rq}")

    chunks = retrieve_top_k(rq)
    state["retrieved_chunks"] = chunks

    print(f"[DEBUG] Retrieved {len(chunks)} chunks")
    return state


def answer_node(state: RAGState):
    print("\n[DEBUG] --- ANSWER NODE ---")
    print(f"[DEBUG] Using {len(state['retrieved_chunks'])} retrieved chunks")

    r = answer_agent.run(state["question"], state["retrieved_chunks"])

    state["answer"] = r.answer
    state["citations"] = r.citations
    state["mode"] = r.mode
    state["confidence"] = r.confidence

    print(f"[DEBUG] Mode: {state['mode']}")
    print(f"[DEBUG] Answer: {state['answer'][:200]}...")
    print(f"[DEBUG] Citations: {state['citations']}")
    print(f"[DEBUG] Confidence: {state['confidence']}")

    return state


def quality_node(state: RAGState):
    print("\n[DEBUG] --- QUALITY NODE ---")
    
    # Only evaluate quality if the mode is 'answer'
    if state.get("mode") != "answer":
        print(f"[DEBUG] Skipping quality check for mode: {state['mode']}")
        state["needs_rerun"] = False
        return state

    print(f"[DEBUG] Evaluating answer quality...")

    q = quality_agent.run(state["question"], state["answer"])

    state["needs_rerun"] = q.needs_rerun

    print(f"[DEBUG] Needs Rerun? {state['needs_rerun']}")
    print(f"[DEBUG] Quality Issues: {q.issues}")

    return state


# ---------- CONDITIONAL EDGE ----------
def should_rerun(state: RAGState):
    print(f"[DEBUG] Checking conditional rerun → {state['needs_rerun']}")
    return state["needs_rerun"]


# ---------- GRAPH CREATION ----------
def build_graph():
    print("[DEBUG] Building LangGraph computation graph...")

    graph = StateGraph(RAGState)

    graph.add_node("rewrite", rewrite_node)
    graph.add_node("retrieval", retrieval_node)
    graph.add_node("answer", answer_node)
    graph.add_node("quality", quality_node)

    graph.set_entry_point("rewrite")

    graph.add_edge("rewrite", "retrieval")
    graph.add_edge("retrieval", "answer")
    graph.add_edge("answer", "quality")

    graph.add_conditional_edges(
        "quality",
        should_rerun,
        {
            True: "answer",
            False: END,
        },
    )

    print("[DEBUG] Graph compiled successfully.")
    return graph.compile()
