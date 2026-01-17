import yaml
import os
import json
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


def build_index():
    config = load_config()

    pdf_dir = config["paths"]["pdf_dir"]
    chunks_file = config["paths"]["chunks_file"]
    index_dir = config["paths"]["index_dir"]

    chunk_size = config["ingestion"]["chunk_size"]
    overlap = config["ingestion"]["chunk_overlap"]

    model_name = config["embedding"]["model_name"]
    print(f"[DEBUG] Using embedding model: {model_name}")
    print(f"[DEBUG] Using chunk_size: {chunk_size}")
    print(f"[DEBUG] Using overlap: {overlap}")
    print(f"[DEBUG] Config loaded")    
    
    
    # Components
    loader = PDFLoader()
    cleaner = TextCleaner()
    chunker = Chunker(chunk_size, overlap)
    embedder = Embedder(model_name)
    index_manager = IndexManager(index_dir)
    print(f"[DEBUG] Components loaded") 

    all_chunks = []

    for pdf in os.listdir(pdf_dir):
        if not pdf.endswith(".pdf"):
            continue

        pdf_path = os.path.join(pdf_dir, pdf)
        print(f"[DEBUG] Found PDF: {pdf_path}")
        pages = loader.load(pdf_path)
        for p in pages:
            p["text"] = cleaner.clean(p["text"])

        chunks = chunker.chunk(pages)
        all_chunks.extend(chunks)

    with open(chunks_file, "w") as f:
        json.dump(all_chunks, f, indent=2)
        print(f"[DEBUG] Chunks Saved at: {chunks_file}")


    chunk_texts = [c["text"] for c in all_chunks]
    embeddings = embedder.embed(chunk_texts)

    index_manager.add(embeddings, all_chunks)
    index_manager.save()

    print("[DEBUG] Index successfully built!")


if __name__ == "__main__":
    build_index()
