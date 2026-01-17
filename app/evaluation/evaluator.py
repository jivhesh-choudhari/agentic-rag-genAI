import csv

class Evaluator:
    """
    Computes precision@k, logs success and failure examples.
    """

    def __init__(self, retriever, metrics=None):
        self.retriever = retriever

    def evaluate(self, eval_path: str) -> dict:
        """
        Runs evaluation on eval_set.csv
        """
        # TODO: implement eval loop
        return {}

    def precision_at_k(self, retrieved: list, gold: list, k: int) -> float:
        """
        Compute precision@k
        """
        # TODO
        return 0.0
