import csv
import os
import json
from datetime import datetime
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
    
    def recall_at_k(self, retrieved: List[Dict], gold: str, k: int) -> float:
        print(f"\n[DEBUG] Computing Recall@{k}")
        retrieved_cits = [self.chunk_to_citation(c) for c in retrieved[:k]]
        return 1.0 if gold in retrieved_cits else 0.0
    
    # -------------------------------------------------------------------------
    def evaluate(self, eval_csv_path: str, output_csv_path: str):

        # Build embeddings and index
        self.prepare_index_for_evaluation()

        # Reload index
        config = load_config()
        index_dir = config["paths"]["index_dir"]
        embed_model = config["embedding"]["model_name"]

        self.retriever.embedder = Embedder(embed_model)
        new_idx = IndexManager(index_dir)
        new_idx.load()
        self.retriever.index_manager = new_idx

        results = []
        success_examples = []
        failure_examples = []

        with open(eval_csv_path, "r") as f:
            reader = csv.DictReader(f)

            for row in reader:
                question = row["question"]
                gold = row["gold_citation"]
                print(f"\n[DEBUG] Evaluating question: {question}")
                print(f"[DEBUG] Gold citation: {gold}")
                retrieved = self.retriever.retrieve_question(question)

                # Compute metrics
                p_at_k_values = {
                    f"precision@{k}": round(self.precision_at_k(retrieved, gold, k), 3)
                    for k in self.ks
                }
                recall5 = round(self.recall_at_k(retrieved, gold, 5), 3)

                # Store citations for logging
                retrieved_citations = [
                    self.chunk_to_citation(c) for c in retrieved
                ]

                # Success/failure categorization
                if gold in retrieved_citations:
                    success_examples.append({
                        "question": question,
                        "gold": gold,
                        "retrieved": retrieved,
                    })
                else:
                    failure_examples.append({
                        "question": question,
                        "gold": gold,
                        "retrieved": retrieved,
                    })

                results.append({
                    "question": question,
                    "gold_citation": gold,
                    **p_at_k_values,
                    "recall@5": recall5,
                    "retrieved_topk": "; ".join(retrieved_citations)
                })

        # Save results CSV
        with open(output_csv_path, "w", newline="") as f:
            fieldnames = ["question", "gold_citation"] + \
                         [f"precision@{k}" for k in self.ks] + \
                         ["recall@5", "retrieved_topk"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        # NEW: Generate Markdown Report
        self._generate_markdown_report(results, success_examples, failure_examples)

        print("\n================ EVALUATION COMPLETE ==================")

    # -------------------------------------------------------------------------
    # NEW FUNCTION — generate retrieval_report_TIMESTAMP.md
    # -------------------------------------------------------------------------
    def _generate_markdown_report(self, results, success_examples, failure_examples):

        config = load_config()
        pdf_dir = config["paths"]["pdf_dir"]
        chunk_size = config["ingestion"]["chunk_size"]
        overlap = config["ingestion"]["chunk_overlap"]
        model = config["embedding"]["model_name"]
        index_dir = config["paths"]["index_dir"]

        pdf_count = len([f for f in os.listdir(pdf_dir) if f.endswith(".pdf")])

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_dir = "eval/reports"
        os.makedirs(report_dir, exist_ok=True)

        report_path = f"{report_dir}/retrieval_report_{timestamp}.md"

        # Aggregate metrics
        avg_p3 = round(sum(r["precision@3"] for r in results) / len(results), 3)
        avg_p5 = round(sum(r["precision@5"] for r in results) / len(results), 3)
        avg_r5 = round(sum(r["recall@5"]    for r in results) / len(results), 3)

        # Create Markdown Content
        md = []

        md.append(f"# Retrieval Evaluation Report — {timestamp}\n")
        md.append("## Run Metadata")
        md.append(f"- PDFs: **{pdf_count}**")
        md.append(f"- Chunk size: **{chunk_size}**")
        md.append(f"- Overlap: **{overlap}**")
        md.append(f"- Embedding model: **{model}**")
        md.append(f"- Index path: `{index_dir}`\n")

        md.append("## Metrics")
        md.append(f"- **precision@3:** {avg_p3}")
        md.append(f"- **precision@5:** {avg_p5}")
        md.append(f"- **recall@5:** {avg_r5}\n")

        # =========================
        # GOOD EXAMPLES
        # =========================
        md.append("## Examples (Good)\n")

        for ex in success_examples[:5]:
            md.append(f"### Q: {ex['question']}")
            md.append(f"- Gold: `{ex['gold']}`")
            md.append("- Retrieved:")
            for r in ex["retrieved"]:
                cit = f"{r['filename']}:{r['page']}"
                md.append(f"  - `{cit}` (score={round(r['score'],3)})")
            md.append("- Answer + citation: *(add after integrating answer agent)*\n")

        # =========================
        # FAILURE EXAMPLES
        # =========================
        md.append("## Examples (Failures)\n")

        for ex in failure_examples[:5]:
            md.append(f"### Q: {ex['question']}")
            md.append(f"- Gold: `{ex['gold']}`")
            md.append("- Retrieved:")
            for r in ex["retrieved"]:
                cit = f"{r['filename']}:{r['page']}"
                md.append(f"  - `{cit}` (score={round(r['score'],3)})")
            md.append("- Why it failed: likely poor chunking / insufficient semantic match")
            md.append("- Fix attempted: *(fill after experiments)*\n")

        # Write file
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md))

        print(f"[DEBUG] Markdown report generated at → {report_path}\n")
