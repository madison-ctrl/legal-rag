"""Cannabis Social Equity entity extractor for LA program documents."""

import logging
import re
from typing import Optional

from ..config import (
    AGENCIES,
    APPLICATION_ROUNDS,
    LEGAL_TERMS,
    LICENSE_TYPES,
    ORGANIZATIONS,
    PROGRAMS,
    STATE_AGENCIES,
)
from ..models import ProcessedChunk, ProcessedDocument

logger = logging.getLogger(__name__)


class CannabisEquityEntityExtractor:
    """
    Extract cannabis social equity-specific entities from documents.
    
    Identifies:
    - LA City agencies (DCR, CEG, City Attorney, etc.)
    - State/Federal agencies (DCC, GoBiz, etc.)
    - Programs (Social Equity Program, Priority Processing, etc.)
    - Application rounds (Round 1, 2, 3)
    - License types (Retail, Delivery, etc.)
    - Organizations (BLACC, SEOWA, etc.)
    - Key legal terms
    - Person names (basic NER)
    """

    def __init__(self):
        """Initialize entity extractor with compiled patterns."""
        # Compile agency patterns
        self.city_agency_pattern = self._build_pattern(AGENCIES)
        self.state_agency_pattern = self._build_pattern(STATE_AGENCIES)
        self.all_agency_pattern = self._build_pattern(AGENCIES + STATE_AGENCIES)
        
        # Compile other entity patterns
        self.program_pattern = self._build_pattern(PROGRAMS)
        self.round_pattern = self._build_pattern(APPLICATION_ROUNDS)
        self.license_pattern = self._build_pattern(LICENSE_TYPES)
        self.org_pattern = self._build_pattern(ORGANIZATIONS)
        self.legal_term_pattern = self._build_pattern(LEGAL_TERMS)
        
        # Person name pattern (basic)
        self.person_pattern = re.compile(
            r'\b([A-Z][a-z]+(?:\s+[A-Z]\.?)?\s+[A-Z][a-z]+)\b'
        )

    def _build_pattern(self, terms: list[str]) -> re.Pattern:
        """Build regex pattern from list of terms."""
        # Sort by length (longest first) to match longer variants first
        sorted_terms = sorted(terms, key=len, reverse=True)
        pattern = r'\b(' + '|'.join(re.escape(t) for t in sorted_terms) + r')\b'
        return re.compile(pattern, re.IGNORECASE)

    def extract_from_document(self, document: ProcessedDocument) -> dict:
        """
        Extract all entities from a document.

        Args:
            document: ProcessedDocument to analyze

        Returns:
            Dict with categorized entity lists
        """
        text = document.raw_text
        return self.extract_from_text(text)

    def extract_from_text(self, text: str) -> dict:
        """
        Extract all entities from text.

        Args:
            text: Text to analyze

        Returns:
            Dict with categorized entity lists
        """
        entities = {
            "agencies": [],
            "city_agencies": [],
            "state_agencies": [],
            "programs": [],
            "application_rounds": [],
            "license_types": [],
            "organizations": [],
            "legal_terms": [],
            "persons": [],
        }

        # Extract city agencies
        city_matches = self.city_agency_pattern.findall(text)
        entities["city_agencies"] = self._dedupe(city_matches)
        
        # Extract state agencies
        state_matches = self.state_agency_pattern.findall(text)
        entities["state_agencies"] = self._dedupe(state_matches)
        
        # All agencies combined
        entities["agencies"] = self._dedupe(city_matches + state_matches)
        
        # Programs
        program_matches = self.program_pattern.findall(text)
        entities["programs"] = self._dedupe(program_matches)
        
        # Application rounds
        round_matches = self.round_pattern.findall(text)
        entities["application_rounds"] = self._dedupe(round_matches)
        
        # License types
        license_matches = self.license_pattern.findall(text)
        entities["license_types"] = self._dedupe(license_matches)
        
        # Organizations
        org_matches = self.org_pattern.findall(text)
        entities["organizations"] = self._dedupe(org_matches)
        
        # Legal terms
        term_matches = self.legal_term_pattern.findall(text)
        entities["legal_terms"] = self._dedupe(term_matches)
        
        # Person names (filter out organizations and known entities)
        person_matches = self.person_pattern.findall(text)
        # Filter out known organizations, agencies, etc.
        known_entities = set(
            e.lower() for e in 
            entities["agencies"] + entities["organizations"] + entities["programs"]
        )
        persons = [
            p for p in person_matches 
            if p.lower() not in known_entities and self._is_likely_person(p)
        ]
        entities["persons"] = self._dedupe(persons)[:20]  # Limit
        
        return entities

    def _dedupe(self, items: list[str]) -> list[str]:
        """Deduplicate list while preserving order."""
        seen = set()
        result = []
        for item in items:
            normalized = item.lower()
            if normalized not in seen:
                seen.add(normalized)
                result.append(item)
        return result

    def _is_likely_person(self, name: str) -> bool:
        """Check if a string is likely a person name."""
        # Filter out common false positives
        false_positives = {
            'social equity', 'city council', 'annual report',
            'executive summary', 'los angeles', 'san francisco',
            'united states', 'city attorney', 'cannabis regulation',
        }
        
        if name.lower() in false_positives:
            return False
        
        # Should have 2+ words
        words = name.split()
        if len(words) < 2:
            return False
        
        # Words should be reasonable length
        if any(len(w) > 15 for w in words):
            return False
        
        return True

    def enrich_chunk(self, chunk: ProcessedChunk) -> ProcessedChunk:
        """
        Enrich a chunk's metadata with extracted entities.

        Args:
            chunk: ProcessedChunk to enrich

        Returns:
            Same chunk with updated metadata
        """
        entities = self.extract_from_text(chunk.content)
        
        # Update metadata fields
        if entities["agencies"]:
            chunk.metadata.entities_mentioned = entities["agencies"][:10]
        
        if entities["license_types"]:
            chunk.metadata.license_types_mentioned = entities["license_types"]
        
        if entities["application_rounds"]:
            chunk.metadata.application_rounds = entities["application_rounds"]
        
        if entities["programs"]:
            chunk.metadata.programs_referenced = entities["programs"]
        
        # Add persons to parties_mentioned if not already there
        if entities["persons"]:
            existing = set(chunk.metadata.parties_mentioned)
            for person in entities["persons"][:5]:
                if person not in existing:
                    chunk.metadata.parties_mentioned.append(person)
        
        return chunk

    def enrich_document(self, document: ProcessedDocument) -> ProcessedDocument:
        """
        Enrich a document's metadata with extracted entities.

        Args:
            document: ProcessedDocument to enrich

        Returns:
            Same document with updated metadata
        """
        entities = self.extract_from_document(document)
        
        # Update document metadata
        if entities["agencies"]:
            document.metadata.entities_mentioned = entities["agencies"][:10]
            # Set primary agency source
            if not document.metadata.agency_source and entities["city_agencies"]:
                document.metadata.agency_source = entities["city_agencies"][0]
        
        if entities["license_types"]:
            document.metadata.license_types_mentioned = entities["license_types"]
        
        if entities["application_rounds"]:
            document.metadata.application_rounds = entities["application_rounds"]
        
        if entities["programs"]:
            document.metadata.programs_referenced = entities["programs"]
        
        if entities["persons"]:
            existing = set(document.metadata.parties_mentioned)
            for person in entities["persons"][:10]:
                if person not in existing:
                    document.metadata.parties_mentioned.append(person)
        
        return document

    def get_entity_summary(self, text: str) -> str:
        """
        Get a human-readable summary of entities in text.

        Args:
            text: Text to analyze

        Returns:
            Formatted summary string
        """
        entities = self.extract_from_text(text)
        
        lines = []
        
        if entities["agencies"]:
            lines.append(f"Agencies: {', '.join(entities['agencies'][:5])}")
        
        if entities["programs"]:
            lines.append(f"Programs: {', '.join(entities['programs'][:5])}")
        
        if entities["application_rounds"]:
            lines.append(f"Rounds: {', '.join(entities['application_rounds'])}")
        
        if entities["license_types"]:
            lines.append(f"License Types: {', '.join(entities['license_types'][:5])}")
        
        if entities["organizations"]:
            lines.append(f"Organizations: {', '.join(entities['organizations'][:5])}")
        
        if entities["persons"]:
            lines.append(f"Persons: {', '.join(entities['persons'][:5])}")
        
        return '\n'.join(lines) if lines else "No cannabis social equity entities found."


# Key dates in LA Social Equity Program history
KEY_DATES = {
    "2017-10": "Proposition M passed - LA cannabis licensing framework",
    "2018-01": "DCR begins accepting license applications",
    "2018-09": "Social Equity Program launched",
    "2019-04": "Round 1 Social Equity licenses issued",
    "2020-03": "COVID-19 impacts licensing",
    "2021-01": "Round 2 applications open",
    "2022-01": "CEG Grant program expanded",
    "2023-01": "Ongoing enforcement and compliance issues",
}


# Key individuals (can be expanded)
KEY_INDIVIDUALS = {
    "Cat Packer": "Former Executive Director, DCR",
    "Michelle Garakian": "DCR official",
    "Danielle Martin": "DCR official",
}

