"""Retrieval evaluation metrics for the Legal RAG system."""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class RetrievalMetrics:
    """
    Compute retrieval quality metrics.
    
    Metrics:
    - MRR (Mean Reciprocal Rank): Average of 1/rank of first relevant result
    - Recall@K: Fraction of relevant documents in top K results
    - Precision@K: Fraction of top K results that are relevant
    - NDCG@K: Normalized Discounted Cumulative Gain
    - Hit Rate@K: Whether any relevant document appears in top K
    """

    @staticmethod
    def reciprocal_rank(
        retrieved_ids: list[str],
        relevant_ids: set[str],
    ) -> float:
        """
        Compute Reciprocal Rank for a single query.

        Args:
            retrieved_ids: List of retrieved document/chunk IDs in order
            relevant_ids: Set of relevant document/chunk IDs

        Returns:
            1/rank of first relevant result, or 0 if none found
        """
        for i, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_ids:
                return 1.0 / i
        return 0.0

    @staticmethod
    def mrr(
        all_retrieved: list[list[str]],
        all_relevant: list[set[str]],
    ) -> float:
        """
        Compute Mean Reciprocal Rank across multiple queries.

        Args:
            all_retrieved: List of retrieved ID lists (one per query)
            all_relevant: List of relevant ID sets (one per query)

        Returns:
            Mean Reciprocal Rank
        """
        if not all_retrieved:
            return 0.0

        total_rr = sum(
            RetrievalMetrics.reciprocal_rank(retrieved, relevant)
            for retrieved, relevant in zip(all_retrieved, all_relevant)
        )
        return total_rr / len(all_retrieved)

    @staticmethod
    def recall_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Compute Recall@K for a single query.

        Args:
            retrieved_ids: List of retrieved document/chunk IDs in order
            relevant_ids: Set of relevant document/chunk IDs
            k: Number of top results to consider

        Returns:
            Fraction of relevant documents found in top K
        """
        if not relevant_ids:
            return 0.0

        top_k = set(retrieved_ids[:k])
        found = len(top_k & relevant_ids)
        return found / len(relevant_ids)

    @staticmethod
    def mean_recall_at_k(
        all_retrieved: list[list[str]],
        all_relevant: list[set[str]],
        k: int,
    ) -> float:
        """
        Compute Mean Recall@K across multiple queries.

        Args:
            all_retrieved: List of retrieved ID lists (one per query)
            all_relevant: List of relevant ID sets (one per query)
            k: Number of top results to consider

        Returns:
            Mean Recall@K
        """
        if not all_retrieved:
            return 0.0

        total_recall = sum(
            RetrievalMetrics.recall_at_k(retrieved, relevant, k)
            for retrieved, relevant in zip(all_retrieved, all_relevant)
        )
        return total_recall / len(all_retrieved)

    @staticmethod
    def precision_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Compute Precision@K for a single query.

        Args:
            retrieved_ids: List of retrieved document/chunk IDs in order
            relevant_ids: Set of relevant document/chunk IDs
            k: Number of top results to consider

        Returns:
            Fraction of top K that are relevant
        """
        top_k = set(retrieved_ids[:k])
        if not top_k:
            return 0.0

        found = len(top_k & relevant_ids)
        return found / len(top_k)

    @staticmethod
    def mean_precision_at_k(
        all_retrieved: list[list[str]],
        all_relevant: list[set[str]],
        k: int,
    ) -> float:
        """
        Compute Mean Precision@K across multiple queries.

        Args:
            all_retrieved: List of retrieved ID lists (one per query)
            all_relevant: List of relevant ID sets (one per query)
            k: Number of top results to consider

        Returns:
            Mean Precision@K
        """
        if not all_retrieved:
            return 0.0

        total_precision = sum(
            RetrievalMetrics.precision_at_k(retrieved, relevant, k)
            for retrieved, relevant in zip(all_retrieved, all_relevant)
        )
        return total_precision / len(all_retrieved)

    @staticmethod
    def hit_rate_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int,
    ) -> float:
        """
        Compute Hit Rate@K for a single query (binary: 1 if any hit, 0 otherwise).

        Args:
            retrieved_ids: List of retrieved document/chunk IDs in order
            relevant_ids: Set of relevant document/chunk IDs
            k: Number of top results to consider

        Returns:
            1.0 if any relevant document in top K, else 0.0
        """
        top_k = set(retrieved_ids[:k])
        return 1.0 if top_k & relevant_ids else 0.0

    @staticmethod
    def mean_hit_rate_at_k(
        all_retrieved: list[list[str]],
        all_relevant: list[set[str]],
        k: int,
    ) -> float:
        """
        Compute Mean Hit Rate@K across multiple queries.

        Args:
            all_retrieved: List of retrieved ID lists (one per query)
            all_relevant: List of relevant ID sets (one per query)
            k: Number of top results to consider

        Returns:
            Mean Hit Rate@K
        """
        if not all_retrieved:
            return 0.0

        total_hits = sum(
            RetrievalMetrics.hit_rate_at_k(retrieved, relevant, k)
            for retrieved, relevant in zip(all_retrieved, all_relevant)
        )
        return total_hits / len(all_retrieved)

    @staticmethod
    def dcg_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int,
        relevance_scores: Optional[dict[str, float]] = None,
    ) -> float:
        """
        Compute Discounted Cumulative Gain@K.

        Args:
            retrieved_ids: List of retrieved document/chunk IDs in order
            relevant_ids: Set of relevant document/chunk IDs
            k: Number of top results to consider
            relevance_scores: Optional dict of relevance scores (default: binary)

        Returns:
            DCG@K score
        """
        import math

        dcg = 0.0
        for i, doc_id in enumerate(retrieved_ids[:k], 1):
            if doc_id in relevant_ids:
                # Use provided relevance score or default to 1.0
                rel = relevance_scores.get(doc_id, 1.0) if relevance_scores else 1.0
                # DCG formula: rel / log2(i + 1)
                dcg += rel / math.log2(i + 1)
        return dcg

    @staticmethod
    def ndcg_at_k(
        retrieved_ids: list[str],
        relevant_ids: set[str],
        k: int,
        relevance_scores: Optional[dict[str, float]] = None,
    ) -> float:
        """
        Compute Normalized Discounted Cumulative Gain@K.

        Args:
            retrieved_ids: List of retrieved document/chunk IDs in order
            relevant_ids: Set of relevant document/chunk IDs
            k: Number of top results to consider
            relevance_scores: Optional dict of relevance scores (default: binary)

        Returns:
            NDCG@K score (0-1)
        """
        if not relevant_ids:
            return 0.0

        # Compute DCG
        dcg = RetrievalMetrics.dcg_at_k(
            retrieved_ids, relevant_ids, k, relevance_scores
        )

        # Compute ideal DCG (perfect ranking)
        if relevance_scores:
            # Sort relevant docs by their relevance scores
            sorted_relevant = sorted(
                relevant_ids,
                key=lambda x: relevance_scores.get(x, 1.0),
                reverse=True,
            )
        else:
            sorted_relevant = list(relevant_ids)

        ideal_dcg = RetrievalMetrics.dcg_at_k(
            sorted_relevant, relevant_ids, k, relevance_scores
        )

        if ideal_dcg == 0:
            return 0.0

        return dcg / ideal_dcg

    @staticmethod
    def mean_ndcg_at_k(
        all_retrieved: list[list[str]],
        all_relevant: list[set[str]],
        k: int,
        all_relevance_scores: Optional[list[dict[str, float]]] = None,
    ) -> float:
        """
        Compute Mean NDCG@K across multiple queries.

        Args:
            all_retrieved: List of retrieved ID lists (one per query)
            all_relevant: List of relevant ID sets (one per query)
            k: Number of top results to consider
            all_relevance_scores: Optional list of relevance score dicts

        Returns:
            Mean NDCG@K
        """
        if not all_retrieved:
            return 0.0

        if all_relevance_scores is None:
            all_relevance_scores = [None] * len(all_retrieved)

        total_ndcg = sum(
            RetrievalMetrics.ndcg_at_k(retrieved, relevant, k, scores)
            for retrieved, relevant, scores in zip(
                all_retrieved, all_relevant, all_relevance_scores
            )
        )
        return total_ndcg / len(all_retrieved)

    @staticmethod
    def compute_all_metrics(
        all_retrieved: list[list[str]],
        all_relevant: list[set[str]],
        k_values: list[int] = None,
    ) -> dict:
        """
        Compute all retrieval metrics at once.

        Args:
            all_retrieved: List of retrieved ID lists (one per query)
            all_relevant: List of relevant ID sets (one per query)
            k_values: K values to compute metrics at (default: [1, 3, 5, 10])

        Returns:
            Dict with all metrics
        """
        if k_values is None:
            k_values = [1, 3, 5, 10]

        results = {
            "mrr": RetrievalMetrics.mrr(all_retrieved, all_relevant),
            "num_queries": len(all_retrieved),
        }

        for k in k_values:
            results[f"recall@{k}"] = RetrievalMetrics.mean_recall_at_k(
                all_retrieved, all_relevant, k
            )
            results[f"precision@{k}"] = RetrievalMetrics.mean_precision_at_k(
                all_retrieved, all_relevant, k
            )
            results[f"hit_rate@{k}"] = RetrievalMetrics.mean_hit_rate_at_k(
                all_retrieved, all_relevant, k
            )
            results[f"ndcg@{k}"] = RetrievalMetrics.mean_ndcg_at_k(
                all_retrieved, all_relevant, k
            )

        return results



