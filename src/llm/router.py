"""LLM router for intelligent model selection."""

import logging
from enum import Enum
from typing import Optional

from ..config import settings

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """Types of queries for routing decisions."""
    
    LEGAL_REASONING = "legal_reasoning"
    DOCUMENT_SUMMARY = "document_summary"
    FACTUAL_LOOKUP = "factual_lookup"
    IMAGE_ANALYSIS = "image_analysis"
    TIMELINE = "timeline"
    COMPARISON = "comparison"
    SIMPLE = "simple"


class LLMRouter:
    """
    Intelligent router that selects the best LLM for each query type.
    
    Routing logic:
    - Legal reasoning → Claude (nuanced analysis)
    - Document summary → GPT-4o (fast, effective)
    - Image analysis → GPT-4o Vision (required)
    - Simple queries → GPT-4o-mini (cost-effective)
    """

    def __init__(self):
        self._openai_client = None
        self._anthropic_client = None
        self._classifier = None

    def _get_openai_client(self):
        """Get OpenAI client."""
        if self._openai_client is None:
            from openai import OpenAI
            self._openai_client = OpenAI(api_key=settings.openai_api_key)
        return self._openai_client

    def _get_anthropic_client(self):
        """Get Anthropic client."""
        if self._anthropic_client is None:
            from anthropic import Anthropic
            self._anthropic_client = Anthropic(api_key=settings.anthropic_api_key)
        return self._anthropic_client

    def classify_query(self, query: str) -> QueryType:
        """
        Classify query type to determine optimal model.

        Args:
            query: User's query

        Returns:
            QueryType enum value
        """
        query_lower = query.lower()

        # Image-related queries
        if any(word in query_lower for word in ['image', 'photo', 'picture', 'chart', 'graph', 'diagram']):
            return QueryType.IMAGE_ANALYSIS

        # Legal reasoning indicators
        legal_indicators = [
            'argue', 'argument', 'analysis', 'implications',
            'interpret', 'significance', 'legal basis',
            'precedent', 'liability', 'damages', 'defense',
            'violation', 'constitutional', 'statute',
        ]
        if any(word in query_lower for word in legal_indicators):
            return QueryType.LEGAL_REASONING

        # Summary indicators
        summary_indicators = ['summarize', 'summary', 'overview', 'brief', 'main points']
        if any(word in query_lower for word in summary_indicators):
            return QueryType.DOCUMENT_SUMMARY

        # Timeline indicators
        timeline_indicators = ['timeline', 'chronolog', 'sequence', 'when did', 'dates']
        if any(word in query_lower for word in timeline_indicators):
            return QueryType.TIMELINE

        # Comparison indicators
        comparison_indicators = ['compare', 'difference', 'versus', 'vs', 'contrast']
        if any(word in query_lower for word in comparison_indicators):
            return QueryType.COMPARISON

        # Factual lookup (short, specific questions)
        if len(query.split()) < 10 and any(query_lower.startswith(w) for w in ['who', 'what', 'where', 'when']):
            return QueryType.FACTUAL_LOOKUP

        # Default to simple for short queries
        if len(query.split()) < 8:
            return QueryType.SIMPLE

        return QueryType.LEGAL_REASONING

    def get_model_for_query(self, query: str) -> tuple[str, str]:
        """
        Get optimal model for a query.

        Args:
            query: User's query

        Returns:
            Tuple of (provider, model_name)
        """
        query_type = self.classify_query(query)

        routing = {
            QueryType.LEGAL_REASONING: ("anthropic", settings.anthropic_model),
            QueryType.DOCUMENT_SUMMARY: ("openai", settings.openai_model),
            QueryType.FACTUAL_LOOKUP: ("openai", "gpt-4o-mini"),
            QueryType.IMAGE_ANALYSIS: ("openai", "gpt-4o"),
            QueryType.TIMELINE: ("openai", settings.openai_model),
            QueryType.COMPARISON: ("anthropic", settings.anthropic_model),
            QueryType.SIMPLE: ("openai", "gpt-4o-mini"),
        }

        provider, model = routing.get(query_type, ("openai", settings.openai_model))
        logger.debug(f"Query type: {query_type} → {provider}/{model}")

        return provider, model

    def generate(
        self,
        query: str,
        context: str,
        system_prompt: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> tuple[str, int]:
        """
        Generate response using the optimal or specified model.

        Args:
            query: User's query
            context: Retrieved context
            system_prompt: System prompt
            provider: Force specific provider
            model: Force specific model

        Returns:
            Tuple of (response_text, total_tokens)
        """
        if provider is None or model is None:
            auto_provider, auto_model = self.get_model_for_query(query)
            provider = provider or auto_provider
            model = model or auto_model

        user_message = f"""Question: {query}

Context:
{context}

Please answer based on the provided context."""

        if provider == "openai":
            return self._generate_openai(system_prompt, user_message, model)
        elif provider == "anthropic":
            return self._generate_anthropic(system_prompt, user_message, model)
        else:
            raise ValueError(f"Unknown provider: {provider}")

    def _generate_openai(
        self,
        system_prompt: str,
        user_message: str,
        model: str,
    ) -> tuple[str, int]:
        """Generate with OpenAI."""
        client = self._get_openai_client()

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=2000,
        )

        return response.choices[0].message.content, response.usage.total_tokens

    def _generate_anthropic(
        self,
        system_prompt: str,
        user_message: str,
        model: str,
    ) -> tuple[str, int]:
        """Generate with Anthropic."""
        client = self._get_anthropic_client()

        response = client.messages.create(
            model=model,
            max_tokens=2000,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )

        tokens = response.usage.input_tokens + response.usage.output_tokens
        return response.content[0].text, tokens

    def analyze_image(
        self,
        image_base64: str,
        prompt: str,
        media_type: str = "image/jpeg",
    ) -> str:
        """
        Analyze an image using GPT-4 Vision.

        Args:
            image_base64: Base64-encoded image
            prompt: Analysis prompt
            media_type: Image MIME type

        Returns:
            Analysis text
        """
        client = self._get_openai_client()

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{image_base64}",
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            max_tokens=1000,
        )

        return response.choices[0].message.content

