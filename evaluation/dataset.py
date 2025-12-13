"""Evaluation dataset handling for the Legal RAG system."""

import json
import logging
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class EvaluationQuery(BaseModel):
    """A single evaluation query with expected results."""

    query_id: str = Field(description="Unique identifier for this query")
    query: str = Field(description="The query text")
    relevant_doc_ids: list[str] = Field(
        default_factory=list,
        description="List of document IDs that are relevant to this query",
    )
    relevant_chunk_ids: list[str] = Field(
        default_factory=list,
        description="List of chunk IDs that are relevant to this query",
    )
    expected_answer_contains: list[str] = Field(
        default_factory=list,
        description="Keywords/phrases the answer should contain",
    )
    case_id: Optional[str] = Field(
        default=None,
        description="Filter to specific case",
    )
    doc_type: Optional[str] = Field(
        default=None,
        description="Filter to specific document type",
    )
    difficulty: str = Field(
        default="medium",
        description="Query difficulty: easy, medium, hard",
    )
    category: str = Field(
        default="general",
        description="Query category for grouping results",
    )


class EvaluationDataset(BaseModel):
    """A collection of evaluation queries."""

    name: str = Field(description="Dataset name")
    description: str = Field(default="", description="Dataset description")
    queries: list[EvaluationQuery] = Field(default_factory=list)

    @classmethod
    def from_json(cls, path: Path | str) -> "EvaluationDataset":
        """
        Load evaluation dataset from JSON file.

        Args:
            path: Path to JSON file

        Returns:
            EvaluationDataset instance
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls(**data)

    def to_json(self, path: Path | str) -> None:
        """
        Save evaluation dataset to JSON file.

        Args:
            path: Path to save JSON file
        """
        path = Path(path)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.model_dump(), f, indent=2)

    def filter_by_case(self, case_id: str) -> "EvaluationDataset":
        """Filter queries to a specific case."""
        filtered = [q for q in self.queries if q.case_id == case_id or q.case_id is None]
        return EvaluationDataset(
            name=f"{self.name} (case: {case_id})",
            description=self.description,
            queries=filtered,
        )

    def filter_by_category(self, category: str) -> "EvaluationDataset":
        """Filter queries to a specific category."""
        filtered = [q for q in self.queries if q.category == category]
        return EvaluationDataset(
            name=f"{self.name} (category: {category})",
            description=self.description,
            queries=filtered,
        )

    def filter_by_difficulty(self, difficulty: str) -> "EvaluationDataset":
        """Filter queries to a specific difficulty."""
        filtered = [q for q in self.queries if q.difficulty == difficulty]
        return EvaluationDataset(
            name=f"{self.name} (difficulty: {difficulty})",
            description=self.description,
            queries=filtered,
        )

    def get_categories(self) -> list[str]:
        """Get unique categories in the dataset."""
        return list(set(q.category for q in self.queries))

    def get_difficulties(self) -> list[str]:
        """Get unique difficulties in the dataset."""
        return list(set(q.difficulty for q in self.queries))

    def __len__(self) -> int:
        return len(self.queries)


def create_sample_dataset() -> EvaluationDataset:
    """
    Create a sample evaluation dataset for the Legal RAG system.

    This provides example queries covering different aspects of
    cannabis social equity cases.

    Returns:
        Sample EvaluationDataset
    """
    queries = [
        # Timeline queries
        EvaluationQuery(
            query_id="timeline_1",
            query="When did Madison Shockley submit the Social Equity application?",
            relevant_doc_ids=["shockley_declaration", "application_timeline"],
            expected_answer_contains=["January", "2023", "application"],
            category="timeline",
            difficulty="easy",
        ),
        EvaluationQuery(
            query_id="timeline_2",
            query="What was the timeline of events in the Shockley case?",
            relevant_doc_ids=["shockley_declaration", "complaint"],
            expected_answer_contains=["application", "DCR", "delay"],
            category="timeline",
            difficulty="medium",
        ),
        # Agency queries
        EvaluationQuery(
            query_id="agency_1",
            query="What role did the DCR play in the Social Equity Program delays?",
            relevant_doc_ids=["complaint", "motion", "deposition"],
            expected_answer_contains=["DCR", "processing", "application"],
            category="agency",
            difficulty="medium",
        ),
        EvaluationQuery(
            query_id="agency_2",
            query="How did the Cannabis Equity Grants program handle funding for applicants?",
            relevant_doc_ids=["ceg_report", "grant_documents"],
            expected_answer_contains=["CEG", "grant", "funding"],
            category="agency",
            difficulty="medium",
        ),
        # Legal claims queries
        EvaluationQuery(
            query_id="legal_1",
            query="What constitutional violations are alleged in the complaint?",
            relevant_doc_ids=["complaint", "motion"],
            expected_answer_contains=["Equal Protection", "Due Process"],
            category="legal",
            difficulty="hard",
        ),
        EvaluationQuery(
            query_id="legal_2",
            query="What evidence supports the discrimination claims?",
            relevant_doc_ids=["declarations", "exhibits"],
            expected_answer_contains=["treatment", "delay", "denial"],
            category="legal",
            difficulty="hard",
        ),
        # Program queries
        EvaluationQuery(
            query_id="program_1",
            query="What is the Social Equity Program supposed to do?",
            relevant_doc_ids=["program_docs", "council_records"],
            expected_answer_contains=["equity", "license", "community"],
            category="program",
            difficulty="easy",
        ),
        EvaluationQuery(
            query_id="program_2",
            query="How many rounds of Social Equity applications were there?",
            relevant_doc_ids=["dcr_reports", "application_docs"],
            expected_answer_contains=["Round 1", "Round 2"],
            category="program",
            difficulty="easy",
        ),
        # Deposition queries
        EvaluationQuery(
            query_id="deposition_1",
            query="What did DCR officials say about the application delays?",
            relevant_doc_ids=["depositions"],
            expected_answer_contains=["delay", "processing", "application"],
            category="deposition",
            difficulty="medium",
        ),
        # Financial queries
        EvaluationQuery(
            query_id="financial_1",
            query="What financial harm did the applicants suffer?",
            relevant_doc_ids=["declarations", "exhibits"],
            expected_answer_contains=["loss", "rent", "revenue"],
            category="financial",
            difficulty="medium",
        ),
    ]

    return EvaluationDataset(
        name="Legal RAG Sample Evaluation Set",
        description="Sample queries for evaluating retrieval quality on cannabis social equity legal documents",
        queries=queries,
    )



