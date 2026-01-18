from dotenv import load_dotenv
load_dotenv()
import os
import json
import numpy as np
from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import Chunker
from app.embeddings.embedder import Embedder
from app.embeddings.index_manager import IndexManager
from app.graph import build_graph
from app.utils.retrieval import setup_retrieval
from app.utils.config import load_config

# Check if OPENAI_API_KEY is set
if "OPENAI_API_KEY" not in os.environ:
    raise EnvironmentError("ERROR: OPENAI_API_KEY not found in environment variables.")
else:
    print("DEBUG: OPENAI_API_KEY found.")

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


def run_query_pipeline(query: str):
    print(f"[DEBUG] Running pipeline for query: {query}")

    config = load_config()

    index_dir = config["paths"]["index_dir"]
    embed_model = config["embedding"]["model_name"]
    top_k = config["retrieval"]["top_k"]

    print("[DEBUG] Initializing retrieval stack...")
    setup_retrieval(index_dir, embed_model, top_k)
    print("[DEBUG] Retrieval setup complete.")

    graph = build_graph()

    init_state = {
        "question": query,
        "rewritten_query": "",
        "retrieved_chunks": [],
        "answer": "",
        "citations": [],
        "mode": "",
        "confidence": 0.0,
        "needs_rerun": False,
    }

    final_state = graph.invoke(init_state)

    return {
        "query": query,
        "rewritten_query": final_state["rewritten_query"],
        "answer": final_state["answer"],
        "citations": final_state["citations"],
        "confidence": final_state["confidence"],
        "mode": final_state["mode"],
        "retrieval_trace": final_state["retrieved_chunks"],  # raw chunks
    }
