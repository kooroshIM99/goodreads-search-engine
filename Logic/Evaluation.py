import math
from typing import List


class Evaluation:
    """Compute standard IR evaluation metrics for ranked retrieval outputs."""

    def __init__(self, name: str):
        self.name = name

    def _validate(self, actual: List[List[str]], predicted: List[List[str]]):
        """Ensure both query lists are aligned by length."""
        if len(actual) != len(predicted):
            raise ValueError("actual and predicted must have the same length")

    def calculate_precision(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate macro precision across queries."""
        self._validate(actual, predicted)
        precisions = []
        for i in range(len(actual)):
            actual_set = set(actual[i])
            predicted_set = set(predicted[i])
            if not predicted_set:
                precisions.append(0.0)
                continue
            true_positives = len(actual_set.intersection(predicted_set))
            precisions.append(true_positives / len(predicted_set))

        return sum(precisions) / len(precisions) if precisions else 0.0

    def calculate_recall(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate macro recall across queries."""
        self._validate(actual, predicted)
        recalls = []
        for i in range(len(actual)):
            actual_set = set(actual[i])
            predicted_set = set(predicted[i])
            if not actual_set:
                continue
            true_positives = len(actual_set.intersection(predicted_set))
            recalls.append(true_positives / len(actual_set))

        return sum(recalls) / len(recalls) if recalls else 0.0

    def calculate_F1(self, precision: float, recall: float) -> float:
        """Calculate F1 score from precision and recall."""
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    def _average_precision_single(self, actual: List[str], predicted: List[str]) -> float:
        """Calculate Average Precision (AP) for a single query."""
        actual_set = set(actual)
        if not actual_set:
            return 0.0

        hits = 0
        sum_of_precisions = 0.0
        for i, p in enumerate(predicted):
            if p in actual_set:
                hits += 1
                sum_of_precisions += hits / (i + 1)

        return sum_of_precisions / len(actual_set)

    def calculate_AP(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate mean AP across all queries."""
        self._validate(actual, predicted)
        ap_scores = [self._average_precision_single(actual[i], predicted[i]) for i in range(len(actual))]
        return sum(ap_scores) / len(ap_scores) if ap_scores else 0.0

    def calculate_MAP(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate MAP (identical to mean AP here)."""
        return self.calculate_AP(actual, predicted)

    def _dcg_single(self, actual: List[str], predicted: List[str]) -> float:
        """Calculate DCG for a single query with binary relevance."""
        actual_set = set(actual)
        dcg = 0.0
        for i, p in enumerate(predicted):
            if p in actual_set:
                dcg += 1.0 / math.log2(i + 2)
        return dcg

    def cacluate_DCG(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate mean DCG across queries."""
        self._validate(actual, predicted)
        dcg_scores = [self._dcg_single(actual[i], predicted[i]) for i in range(len(actual))]
        return sum(dcg_scores) / len(dcg_scores) if dcg_scores else 0.0

    def cacluate_NDCG(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate mean NDCG across queries."""
        self._validate(actual, predicted)
        ndcg_scores = []

        for i in range(len(actual)):
            pred = predicted[i]
            act_set = set(actual[i])

            dcg = self._dcg_single(list(act_set), pred)
            ideal_pred = sorted(pred, key=lambda doc_id: 1 if doc_id in act_set else 0, reverse=True)
            idcg = self._dcg_single(list(act_set), ideal_pred[: len(act_set)])
            ndcg_scores.append(0.0 if idcg == 0 else dcg / idcg)

        return sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0

    def _rr_single(self, actual: List[str], predicted: List[str]) -> float:
        """Calculate reciprocal rank for a single query."""
        actual_set = set(actual)
        for i, p in enumerate(predicted):
            if p in actual_set:
                return 1.0 / (i + 1)
        return 0.0

    def cacluate_MRR(self, actual: List[List[str]], predicted: List[List[str]]) -> float:
        """Calculate mean reciprocal rank across queries."""
        self._validate(actual, predicted)
        rr_scores = [self._rr_single(actual[i], predicted[i]) for i in range(len(actual))]
        return sum(rr_scores) / len(rr_scores) if rr_scores else 0.0

    def print_evaluation(self, precision, recall, f1, ap, map_score, dcg, ndcg, mrr):
        """Print metrics in a compact report."""
        print(f"--- Evaluation for: {self.name} ---")
        print(f"Precision = {precision:.6f}")
        print(f"Recall    = {recall:.6f}")
        print(f"F1-score  = {f1:.6f}")
        print(f"MAP       = {map_score:.6f}")
        print(f"NDCG      = {ndcg:.6f}")
        print(f"MRR       = {mrr:.6f}")
        print("--------------------------------------")

    def log_evaluation(self, precision, recall, f1, ap, map_score, dcg, ndcg, mrr):
        """Log metrics to Weights & Biases when an active run exists."""
        try:
            import wandb

            if wandb.run is not None:
                wandb.log(
                    {
                        f"{self.name}_precision": precision,
                        f"{self.name}_recall": recall,
                        f"{self.name}_f1": f1,
                        f"{self.name}_map": map_score,
                        f"{self.name}_ndcg": ndcg,
                        f"{self.name}_mrr": mrr,
                    }
                )
        except ImportError:
            pass
        except Exception as e:
            print(f"Could not log to wandb: {e}")

    def calculate_evaluation(self, actual: List[List[str]], predicted: List[List[str]]):
        """Compute and print the full metric set for a run."""
        precision = self.calculate_precision(actual, predicted)
        recall = self.calculate_recall(actual, predicted)
        f1 = self.calculate_F1(precision, recall)
        ap = self.calculate_AP(actual, predicted)
        map_score = self.calculate_MAP(actual, predicted)
        dcg = self.cacluate_DCG(actual, predicted)
        ndcg = self.cacluate_NDCG(actual, predicted)
        mrr = self.cacluate_MRR(actual, predicted)

        self.print_evaluation(precision, recall, f1, ap, map_score, dcg, ndcg, mrr)
        self.log_evaluation(precision, recall, f1, ap, map_score, dcg, ndcg, mrr)
