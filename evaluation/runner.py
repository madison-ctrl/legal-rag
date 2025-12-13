"""Evaluation runner for the Legal RAG system."""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from .dataset import EvaluationDataset, EvaluationQuery
from .metrics import RetrievalMetrics

logger = logging.getLogger(__name__)


class QueryResult(BaseModel):
    """Result of a single query evaluation."""

    query_id: str
    query: str
    retrieved_ids: list[str] = Field(default_factory=list)
    relevant_ids: set[str] = Field(default_factory=set)
    retrieval_time_seconds: float = 0.0
    generation_time_seconds: float = 0.0
    answer: str = ""
    answer_contains_expected: bool = False
    
    class Config:
        arbitrary_types_allowed = True


class EvaluationResult(BaseModel):
    """Complete evaluation results."""

    dataset_name: str
    run_timestamp: str
    num_queries: int
    total_time_seconds: float
    metrics: dict = Field(default_factory=dict)
    per_query_results: list[QueryResult] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)

    def to_json(self, path: Path | str) -> None:
        """Save results to JSON file."""
        path = Path(path)
        with open(path, "w", encoding="utf-8") as f:
            # Convert sets to lists for JSON serialization
            data = self.model_dump()
            for result in data["per_query_results"]:
                result["relevant_ids"] = list(result["relevant_ids"])
            json.dump(data, f, indent=2)

    def print_summary(self) -> None:
        """Print a summary of the evaluation results."""
        print(f"\n{'='*60}")
        print(f"Evaluation Results: {self.dataset_name}")
        print(f"{'='*60}")
        print(f"Queries evaluated: {self.num_queries}")
        print(f"Total time: {self.total_time_seconds:.2f}s")
        print(f"\nRetrieval Metrics:")
        print(f"  MRR: {self.metrics.get('mrr', 0):.4f}")
        
        for k in [1, 3, 5, 10]:
            if f"recall@{k}" in self.metrics:
                print(f"  Recall@{k}: {self.metrics[f'recall@{k}']:.4f}")
                print(f"  Precision@{k}: {self.metrics[f'precision@{k}']:.4f}")
                print(f"  Hit Rate@{k}: {self.metrics[f'hit_rate@{k}']:.4f}")
                print(f"  NDCG@{k}: {self.metrics[f'ndcg@{k}']:.4f}")
        
        print(f"{'='*60}\n")


class EvaluationRunner:
    """
    Run evaluations on the Legal RAG system.
    
    Evaluates both retrieval quality (MRR, Recall, etc.) and
    optionally answer quality.
    """

    def __init__(
        self,
        retrieval_limit: int = 20,
        k_values: list[int] = None,
        evaluate_answers: bool = False,
    ):
        """
        Initialize the evaluation runner.

        Args:
            retrieval_limit: Number of results to retrieve per query
            k_values: K values for metrics (default: [1, 3, 5, 10])
            evaluate_answers: Whether to evaluate answer quality
        """
        self.retrieval_limit = retrieval_limit
        self.k_values = k_values or [1, 3, 5, 10]
        self.evaluate_answers = evaluate_answers
        
        self._searcher = None
        self._rag_chain = None

    def _get_searcher(self):
        """Get hybrid searcher instance."""
        if self._searcher is None:
            from src.retrieval import HybridSearcher
            self._searcher = HybridSearcher()
        return self._searcher

    def _get_rag_chain(self):
        """Get RAG chain instance."""
        if self._rag_chain is None:
            from src.retrieval import RAGChain
            self._rag_chain = RAGChain()
        return self._rag_chain

    def _build_filters(self, query: EvaluationQuery):
        """Build query filters from evaluation query."""
        from src.models import CaseId, DocumentType, QueryFilters

        filters = None
        if query.case_id or query.doc_type:
            case_ids = [CaseId(query.case_id)] if query.case_id else None
            doc_types = [DocumentType(query.doc_type)] if query.doc_type else None
            filters = QueryFilters(case_ids=case_ids, doc_types=doc_types)
        return filters

    def evaluate_retrieval(
        self,
        dataset: EvaluationDataset,
        use_reranking: bool = True,
    ) -> EvaluationResult:
        """
        Evaluate retrieval quality on a dataset.

        Args:
            dataset: Evaluation dataset
            use_reranking: Whether to use reranking

        Returns:
            EvaluationResult with metrics
        """
        logger.info(f"Starting retrieval evaluation on {len(dataset)} queries")
        start_time = time.time()
        
        searcher = self._get_searcher()
        
        all_retrieved = []
        all_relevant = []
        per_query_results = []

        for i, query in enumerate(dataset.queries, 1):
            logger.debug(f"Evaluating query {i}/{len(dataset)}: {query.query[:50]}...")
            
            query_start = time.time()
            
            # Build filters
            filters = self._build_filters(query)
            
            # Run search
            results = searcher.search(
                query=query.query,
                filters=filters,
                limit=self.retrieval_limit,
            )
            
            query_time = time.time() - query_start
            
            # Get retrieved IDs (prioritize chunk IDs, fall back to doc IDs)
            retrieved_ids = [r.chunk_id for r in results]
            
            # Get relevant IDs (use chunk IDs if available, else doc IDs)
            if query.relevant_chunk_ids:
                relevant_ids = set(query.relevant_chunk_ids)
            else:
                # Map from doc IDs to retrieved chunk IDs
                relevant_ids = set()
                for r in results:
                    if r.metadata.parent_doc_id in query.relevant_doc_ids:
                        relevant_ids.add(r.chunk_id)
            
            all_retrieved.append(retrieved_ids)
            all_relevant.append(relevant_ids)
            
            per_query_results.append(QueryResult(
                query_id=query.query_id,
                query=query.query,
                retrieved_ids=retrieved_ids,
                relevant_ids=relevant_ids,
                retrieval_time_seconds=query_time,
            ))

        # Compute metrics
        metrics = RetrievalMetrics.compute_all_metrics(
            all_retrieved, all_relevant, self.k_values
        )

        total_time = time.time() - start_time
        logger.info(f"Evaluation complete in {total_time:.2f}s. MRR: {metrics['mrr']:.4f}")

        return EvaluationResult(
            dataset_name=dataset.name,
            run_timestamp=datetime.now().isoformat(),
            num_queries=len(dataset),
            total_time_seconds=total_time,
            metrics=metrics,
            per_query_results=per_query_results,
            config={
                "retrieval_limit": self.retrieval_limit,
                "k_values": self.k_values,
                "use_reranking": use_reranking,
            },
        )

    def evaluate_full_rag(
        self,
        dataset: EvaluationDataset,
        provider: str = "openai",
    ) -> EvaluationResult:
        """
        Evaluate full RAG pipeline including answer generation.

        Args:
            dataset: Evaluation dataset
            provider: LLM provider to use

        Returns:
            EvaluationResult with metrics and answers
        """
        logger.info(f"Starting full RAG evaluation on {len(dataset)} queries")
        start_time = time.time()
        
        rag_chain = self._get_rag_chain()
        
        all_retrieved = []
        all_relevant = []
        per_query_results = []

        for i, query in enumerate(dataset.queries, 1):
            logger.debug(f"Evaluating query {i}/{len(dataset)}: {query.query[:50]}...")
            
            query_start = time.time()
            
            # Build filters
            filters = self._build_filters(query)
            
            # Run full RAG
            response = rag_chain.query(
                question=query.query,
                filters=filters,
                provider=provider,
                include_sources=True,
                use_cache=False,  # Don't use cache for evaluation
            )
            
            total_query_time = time.time() - query_start
            retrieval_time = total_query_time * 0.3  # Estimate
            generation_time = total_query_time * 0.7  # Estimate
            
            # Get retrieved IDs
            retrieved_ids = [s.chunk_id for s in response.sources]
            
            # Get relevant IDs
            if query.relevant_chunk_ids:
                relevant_ids = set(query.relevant_chunk_ids)
            else:
                relevant_ids = set()
                for s in response.sources:
                    if s.metadata.parent_doc_id in query.relevant_doc_ids:
                        relevant_ids.add(s.chunk_id)
            
            # Check if answer contains expected content
            answer_correct = all(
                expected.lower() in response.answer.lower()
                for expected in query.expected_answer_contains
            ) if query.expected_answer_contains else True
            
            all_retrieved.append(retrieved_ids)
            all_relevant.append(relevant_ids)
            
            per_query_results.append(QueryResult(
                query_id=query.query_id,
                query=query.query,
                retrieved_ids=retrieved_ids,
                relevant_ids=relevant_ids,
                retrieval_time_seconds=retrieval_time,
                generation_time_seconds=generation_time,
                answer=response.answer,
                answer_contains_expected=answer_correct,
            ))

        # Compute retrieval metrics
        metrics = RetrievalMetrics.compute_all_metrics(
            all_retrieved, all_relevant, self.k_values
        )
        
        # Add answer accuracy
        if self.evaluate_answers:
            correct_answers = sum(1 for r in per_query_results if r.answer_contains_expected)
            metrics["answer_accuracy"] = correct_answers / len(per_query_results)

        total_time = time.time() - start_time
        logger.info(f"Full RAG evaluation complete in {total_time:.2f}s")

        return EvaluationResult(
            dataset_name=dataset.name,
            run_timestamp=datetime.now().isoformat(),
            num_queries=len(dataset),
            total_time_seconds=total_time,
            metrics=metrics,
            per_query_results=per_query_results,
            config={
                "retrieval_limit": self.retrieval_limit,
                "k_values": self.k_values,
                "provider": provider,
                "evaluate_answers": self.evaluate_answers,
            },
        )

    def compare_configurations(
        self,
        dataset: EvaluationDataset,
        configs: list[dict],
    ) -> dict:
        """
        Compare different retrieval configurations.

        Args:
            dataset: Evaluation dataset
            configs: List of config dicts with 'name' and settings

        Returns:
            Dict with comparison results
        """
        results = {}
        
        for config in configs:
            name = config.get("name", "unnamed")
            logger.info(f"Evaluating configuration: {name}")
            
            # Apply config
            self.retrieval_limit = config.get("retrieval_limit", self.retrieval_limit)
            
            # Run evaluation
            result = self.evaluate_retrieval(
                dataset,
                use_reranking=config.get("use_reranking", True),
            )
            
            results[name] = {
                "mrr": result.metrics["mrr"],
                "recall@5": result.metrics.get("recall@5", 0),
                "precision@5": result.metrics.get("precision@5", 0),
                "time": result.total_time_seconds,
            }
        
        return results



