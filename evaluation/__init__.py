"""Evaluation framework for the Legal RAG system."""

from .metrics import RetrievalMetrics
from .dataset import EvaluationDataset
from .runner import EvaluationRunner

__all__ = ["RetrievalMetrics", "EvaluationDataset", "EvaluationRunner"]



