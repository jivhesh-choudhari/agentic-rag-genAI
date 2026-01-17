import csv
import os
import json
from typing import List, Dict

from app.ingestion.pdf_loader import PDFLoader
from app.ingestion.text_cleaner import TextCleaner
from app.ingestion.chunker import Chunker
from app.embeddings.embedder import Embedder
from app.embeddings.index_manager import IndexManager
from app.utils.config import load_config


class Evaluator:
    """
    Evaluates retrieval using precision@k.
    """

    def __init__(self, retriever, ks=[3, 5]):
        self.retriever = retriever
        self.ks = ks

        print("\n[DEBUG] Evaluator initialized")
        print("[DEBUG] ks =", ks)
        print("[DEBUG] Retriever =", retriever)

    # -------------------------------------------------------------------------
    # NEW: Build embeddings + index for evaluation
    # -------------------------------------------------------------------------
    def prepare_index_for_evaluation(self):

        print("\n================ INDEX BUILD (EVAL) ================")
        config = load_config()

        pdf_dir   = config["paths"]["pdf_dir"]
        chunks_file = config["paths"]["chunks_file"]
        index_dir = config["paths"]["index_dir"]

        chunk_size = config["ingestion"]["chunk_size"]
        overlap    = config["ingestion"]["chunk_overlap"]
        model_name = config["embedding"]["model_name"]

        print(f"[DEBUG] Using embedding model: {model_name}")
        print(f"[DEBUG] Using chunk_size: {chunk_size}")
        print(f"[DEBUG] Using overlap: {overlap}")
        print(f"[DEBUG] pdf_dir = {pdf_dir}")
        print(f"[DEBUG] index_dir = {index_dir}")
        print("====================================================\n")

        loader = PDFLoader()
        cleaner = TextCleaner()
        chunker = Chunker(chunk_size, overlap)
        embedder = Embedder(model_name)
        index_manager = IndexManager(index_dir)

        all_chunks = []

        print("[DEBUG] Scanning PDFs for evaluation...")

        for pdf in os.listdir(pdf_dir):
            if not pdf.endswith(".pdf"):
                continue

            pdf_path = os.path.join(pdf_dir, pdf)
            print(f"[DEBUG] Found PDF: {pdf_path}")

            pages = loader.load(pdf_path)
            for p in pages:
                p["text"] = cleaner.clean(p["text"])

            chunks = chunker.chunk(pages)
            print(f"[DEBUG] Generated {len(chunks)} chunks from {pdf}")

            all_chunks.extend(chunks)

        print(f"\n[DEBUG] TOTAL chunks generated: {len(all_chunks)}")

        # Save chunks file for inspection
        with open(chunks_file, "w") as f:
            json.dump(all_chunks, f, indent=2)
            print(f"[DEBUG] Chunks saved at: {chunks_file}")

        print("\n[DEBUG] Embedding chunks...")
        chunk_texts = [c["text"] for c in all_chunks]
        embeddings = embedder.embed(chunk_texts)
        print("[DEBUG] Embeddings generated!")

        print("\n[DEBUG] Adding embeddings to FAISS index...")
        index_manager.add(embeddings, all_chunks)
        index_manager.save()

        print("\n[DEBUG] Index successfully built for evaluation!")
        print("================ INDEX BUILD COMPLETE ===============\n")

    # -------------------------------------------------------------------------

    @staticmethod
    def chunk_to_citation(chunk: Dict) -> str:
        try:
            return f"{chunk['filename']}:{chunk['page']}"
        except Exception as e:
            print("\n[ERROR] Failed converting chunk to citation!")
            print("[ERROR] Chunk:", chunk)
            raise e

    def precision_at_k(self, retrieved: List[Dict], gold: str, k: int) -> float:
        print(f"\n[DEBUG] Computing precision@{k}")
        topk = retrieved[:k]

        topk_citations = [self.chunk_to_citation(c) for c in topk]
        hits = sum(1 for cit in topk_citations if cit == gold)

        return hits / k

    # -------------------------------------------------------------------------

    def evaluate(self, eval_csv_path: str, output_csv_path: str):

        # NEW: Always build embeddings + index first
        self.prepare_index_for_evaluation()

        print("\n[DEBUG] Reloading index in Retriever after rebuild...")

        print("\n[DEBUG] Reloading index in Retriever after rebuild...")

        config = load_config()
        index_dir = config["paths"]["index_dir"]
        embed_model = config["embedding"]["model_name"]

        # Reload embedding model
        self.retriever.embedder = Embedder(embed_model)

        # Reload FAISS index + metadata
        new_idx = IndexManager(index_dir)
        new_idx.load()

        # Assign to retriever
        self.retriever.index_manager = new_idx

        print("[DEBUG] Retriever index reloaded. New size =", new_idx.index.ntotal)

        print("\n\n================ EVALUATION START ================")

        results = []
        success_examples = []
        failure_examples = []

        with open(eval_csv_path, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                question = row["question"]
                gold = row["gold_citation"]

                print("\n--------------------------------------------------")
                print("[DEBUG] Question:", question)
                print("[DEBUG] Gold:", gold)
                print("--------------------------------------------------")

                print("[DEBUG] Calling retriever.retrieve_question()...")
                retrieved = self.retriever.retrieve_question(question)

                # Debug retrieved chunks
                print("\n[DEBUG] Retrieved chunks:")
                for i, c in enumerate(retrieved):
                    print(f"   {i}. {c}")

                # Precision@k
                p_at_k_values = {
                    f"precision@{k}": round(self.precision_at_k(retrieved, gold, k), 3)
                    for k in self.ks
                }

                retrieved_citations = [
                    self.chunk_to_citation(c) for c in retrieved
                ]

                # Success / failure list
                if gold in retrieved_citations:
                    print("[DEBUG] SUCCESS — gold found")
                    success_examples.append({
                        "question": question,
                        "gold": gold,
                        "top_retrieved": "; ".join(retrieved_citations)
                    })
                else:
                    print("[DEBUG] FAILURE — gold NOT found")
                    failure_examples.append({
                        "question": question,
                        "gold": gold,
                        "top_retrieved": "; ".join(retrieved_citations)
                    })

                results.append({
                    "question": question,
                    "gold_citation": gold,
                    **p_at_k_values,
                    "retrieved_topk": "; ".join(retrieved_citations)
                })

        # Save reports
        with open(output_csv_path, "w", newline="") as f:
            fieldnames = ["question", "gold_citation"] + \
                         [f"precision@{k}" for k in self.ks] + \
                         ["retrieved_topk"]

            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        self._write_examples(success_examples, output_csv_path.replace(".csv", "_success.csv"))
        self._write_examples(failure_examples, output_csv_path.replace(".csv", "_failure.csv"))

        print("\n================ EVALUATION COMPLETE ==================")

    def _write_examples(self, rows: List[Dict], path: str):
        print(f"[DEBUG] Saving examples → {path}")
        with open(path, "w", newline="") as f:
            fieldnames = ["question", "gold", "top_retrieved"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
