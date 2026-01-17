import csv

class Evaluator:
    """
    Evaluates retrieval quality using precision@k.
    """

    def __init__(self, retriever, top_k=5):
        self.retriever = retriever
        self.top_k = top_k

    @staticmethod
    def precision_at_k(retrieved, gold, k):
        """
        Compute precision@k: fraction of top-k retrieved chunks that match gold citation.
        """
        top_k_retrieved = [c["filename"] + ":" + str(c["page"]) for c in retrieved[:k]]
        hits = sum(1 for t in top_k_retrieved if t == gold)
        return hits / k

    def evaluate(self, eval_csv_path, report_path):
        """
        Runs evaluation on eval_set.csv and writes retrieval_report.md
        """
        results = []

        with open(eval_csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                question = row["question"]
                gold_citation = row["gold_citation"]

                # Retrieve top-k chunks
                retrieved = self.retriever.retrieve_question(question)  # We'll implement this wrapper below

                # Compute precision@k
                prec = self.precision_at_k(retrieved, gold_citation, self.top_k)

                # Store result
                results.append({
                    "question": question,
                    "gold": gold_citation,
                    "precision@k": round(prec, 3),
                    "retrieved_topk": [c["filename"] + ":" + str(c["page"]) for c in retrieved]
                })

        # Write report
        with open(report_path, "w") as f:
            f.write("# Retrieval Evaluation Report\n\n")
            for r in results:
                f.write(f"**Question:** {r['question']}\n\n")
                f.write(f"**Gold Citation:** {r['gold']}\n\n")
                f.write(f"**Precision@{self.top_k}:** {r['precision@k']}\n\n")
                f.write(f"**Top-{self.top_k} Retrieved:** {r['retrieved_topk']}\n\n")
                f.write("---\n\n")

        print(f"Evaluation completed! Report saved at {report_path}")
