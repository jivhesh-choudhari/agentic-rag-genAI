import yaml
from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import Chunker
from app.embeddings.embedder import Embedder
from app.embeddings.index_manager import IndexManager
from app.retrieval.retriever import Retriever
from app.retrieval.trace_formatter import TraceFormatter
from app.agents.query_agent import QueryAgent
from app.agents.answer_agent import AnswerAgent


def load_config():
    """Load YAML config."""
    with open("config.yml", "r") as f:
        return yaml.safe_load(f)


def main():
    """
    Simple CLI-like runner for the full Agentic RAG pipeline.
    """
    config = load_config()

    # TODO: Build CLI or FastAPI here
    print("Agentic RAG System Ready.")
    # Example pipeline steps will go here.

if __name__ == "__main__":
    main()
