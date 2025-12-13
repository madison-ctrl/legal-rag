"""Legal-aware chunker that preserves citations and legal document structure."""

import logging
import re
from typing import Optional

from ..models import ChunkMetadata, DocumentType, ProcessedChunk, ProcessedDocument
from .semantic_chunker import SemanticChunker

logger = logging.getLogger(__name__)


class LegalChunker(SemanticChunker):
    """
    Chunker specialized for legal documents.
    
    Features:
    - Preserves legal citations intact
    - Handles depositions (Q&A format)
    - Maintains exhibit references
    - Respects Bates numbering
    - Keeps section/subsection numbering
    """

    # Legal citation patterns
    CITATION_PATTERNS = [
        # Case citations: Smith v. Jones, 123 F.3d 456 (9th Cir. 2020)
        r'\b[A-Z][a-z]+\s+v\.\s+[A-Z][a-z]+,?\s*\d+\s+[A-Z]\.\s*\d*[a-z]*\s*\d+',
        # U.S. Code: 42 U.S.C. § 1983
        r'\d+\s+U\.S\.C\.\s*§\s*\d+',
        # California codes: Cal. Civ. Code § 123
        r'Cal\.\s+[A-Z][a-z]+\.?\s+Code\s*§\s*\d+',
        # Federal Register
        r'\d+\s+Fed\.\s*Reg\.\s*\d+',
        # Court rules: Fed. R. Civ. P. 12(b)(6)
        r'Fed\.\s*R\.\s*[A-Z][a-z]+\.\s*P\.\s*\d+',
    ]

    # Q&A pattern for depositions
    QA_PATTERN = r'^(Q\.|A\.|Q:|A:|QUESTION:|ANSWER:)\s*'

    # Exhibit references
    EXHIBIT_PATTERN = r'Exhibit\s+[A-Z0-9]+(-\d+)?'

    # Bates numbers
    BATES_PATTERN = r'[A-Z]{2,}\d{4,}'

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        preserve_qa_pairs: bool = True,
        min_qa_per_chunk: int = 2,
    ):
        """
        Initialize the legal chunker.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks
            preserve_qa_pairs: Keep Q&A pairs together in depositions
            min_qa_per_chunk: Minimum Q&A pairs per chunk for depositions
        """
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.preserve_qa_pairs = preserve_qa_pairs
        self.min_qa_per_chunk = min_qa_per_chunk

    def chunk_document(self, document: ProcessedDocument) -> list[ProcessedChunk]:
        """
        Chunk a legal document with specialized handling.

        Routes to appropriate chunking strategy based on document type.
        """
        doc_type = document.metadata.doc_type
        text = document.raw_text

        if not text.strip():
            logger.warning(f"Empty document: {document.metadata.filename}")
            return []

        # Route based on document type
        if doc_type == DocumentType.DEPOSITION and self.preserve_qa_pairs:
            chunks = self._chunk_deposition(text, document)
        elif doc_type == DocumentType.TRANSCRIPT:
            chunks = self._chunk_transcript(text, document)
        else:
            chunks = self._chunk_legal_document(text, document)

        # Post-process all chunks
        for chunk in chunks:
            self._enrich_legal_metadata(chunk)

        logger.info(
            f"Chunked legal document {document.metadata.filename}: "
            f"{len(chunks)} chunks"
        )

        return chunks

    def _chunk_legal_document(
        self,
        text: str,
        document: ProcessedDocument,
    ) -> list[ProcessedChunk]:
        """Chunk a general legal document while preserving citations."""
        # First, protect citations from being split
        text, citation_map = self._protect_citations(text)

        # Use parent chunking logic
        chunks = super().chunk_document(
            ProcessedDocument(
                metadata=document.metadata,
                raw_text=text,
            )
        )

        # Restore citations
        for chunk in chunks:
            chunk.content = self._restore_citations(chunk.content, citation_map)

        return chunks

    def _chunk_deposition(
        self,
        text: str,
        document: ProcessedDocument,
    ) -> list[ProcessedChunk]:
        """Chunk deposition keeping Q&A pairs together."""
        # Parse Q&A pairs
        qa_pairs = self._parse_qa_pairs(text)

        if not qa_pairs:
            # Fall back to regular chunking if no Q&A found
            return self._chunk_legal_document(text, document)

        chunks = []
        current_pairs = []
        current_tokens = 0
        chunk_index = 0

        for qa in qa_pairs:
            qa_text = f"Q: {qa['question']}\nA: {qa['answer']}"
            qa_tokens = self._count_tokens(qa_text)

            # Check if we need to start a new chunk
            if (current_tokens + qa_tokens > self.chunk_size and 
                len(current_pairs) >= self.min_qa_per_chunk):
                # Create chunk from current pairs
                chunk = self._create_qa_chunk(
                    current_pairs, document, chunk_index
                )
                chunks.append(chunk)
                chunk_index += 1

                # Keep last pair for overlap
                current_pairs = [current_pairs[-1]] if current_pairs else []
                current_tokens = self._count_tokens(
                    self._format_qa_pairs(current_pairs)
                )

            current_pairs.append(qa)
            current_tokens += qa_tokens

        # Don't forget last chunk
        if current_pairs:
            chunk = self._create_qa_chunk(current_pairs, document, chunk_index)
            chunks.append(chunk)

        # Update total counts
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total

        return chunks

    def _parse_qa_pairs(self, text: str) -> list[dict]:
        """Parse deposition text into Q&A pairs."""
        pairs = []
        lines = text.split('\n')

        current_q = None
        current_a = []

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if this is a question
            if re.match(r'^(Q\.|Q:|QUESTION:)\s*', line, re.IGNORECASE):
                # Save previous pair
                if current_q is not None:
                    pairs.append({
                        'question': current_q,
                        'answer': ' '.join(current_a).strip(),
                    })
                current_q = re.sub(r'^(Q\.|Q:|QUESTION:)\s*', '', line, flags=re.IGNORECASE)
                current_a = []

            # Check if this is an answer
            elif re.match(r'^(A\.|A:|ANSWER:)\s*', line, re.IGNORECASE):
                answer_text = re.sub(r'^(A\.|A:|ANSWER:)\s*', '', line, flags=re.IGNORECASE)
                current_a.append(answer_text)

            # Continuation of previous
            elif current_a is not None:
                current_a.append(line)
            elif current_q is not None:
                current_q += ' ' + line

        # Don't forget last pair
        if current_q is not None:
            pairs.append({
                'question': current_q,
                'answer': ' '.join(current_a).strip(),
            })

        return pairs

    def _format_qa_pairs(self, pairs: list[dict]) -> str:
        """Format Q&A pairs into text."""
        lines = []
        for qa in pairs:
            lines.append(f"Q: {qa['question']}")
            lines.append(f"A: {qa['answer']}")
            lines.append("")
        return '\n'.join(lines)

    def _create_qa_chunk(
        self,
        pairs: list[dict],
        document: ProcessedDocument,
        chunk_index: int,
    ) -> ProcessedChunk:
        """Create a chunk from Q&A pairs."""
        content = self._format_qa_pairs(pairs)

        metadata = ChunkMetadata(
            parent_doc_id=document.metadata.doc_id,
            chunk_index=chunk_index,
            total_chunks=0,
            filename=document.metadata.filename,
            file_type=document.metadata.file_type,
            case_id=document.metadata.case_id,
            case_name=document.metadata.case_name,
            doc_type=document.metadata.doc_type,
            document_date=document.metadata.document_date,
            exhibit_number=document.metadata.exhibit_number,
            confidentiality=document.metadata.confidentiality,
            tags=document.metadata.tags.copy(),
            content_type="text",
        )

        return ProcessedChunk(
            content=content,
            metadata=metadata,
            token_count=self._count_tokens(content),
        )

    def _chunk_transcript(
        self,
        text: str,
        document: ProcessedDocument,
    ) -> list[ProcessedChunk]:
        """Chunk transcript with speaker awareness."""
        # For now, use regular chunking
        # Could be enhanced to preserve speaker turns
        return self._chunk_legal_document(text, document)

    def _protect_citations(self, text: str) -> tuple[str, dict]:
        """
        Replace citations with placeholders to prevent splitting.
        
        Returns (modified_text, citation_map).
        """
        citation_map = {}
        counter = 0

        for pattern in self.CITATION_PATTERNS:
            for match in re.finditer(pattern, text):
                citation = match.group()
                placeholder = f"__CITATION_{counter}__"
                citation_map[placeholder] = citation
                text = text.replace(citation, placeholder, 1)
                counter += 1

        return text, citation_map

    def _restore_citations(self, text: str, citation_map: dict) -> str:
        """Restore citations from placeholders."""
        for placeholder, citation in citation_map.items():
            text = text.replace(placeholder, citation)
        return text

    def _enrich_legal_metadata(self, chunk: ProcessedChunk) -> None:
        """Extract and add legal-specific metadata to chunk."""
        content = chunk.content

        # Find citations
        citations = []
        for pattern in self.CITATION_PATTERNS:
            citations.extend(re.findall(pattern, content))
        
        if citations:
            chunk.metadata.has_citation = True
            chunk.metadata.citation_references = citations[:10]  # Limit

        # Find exhibit references
        exhibits = re.findall(self.EXHIBIT_PATTERN, content, re.IGNORECASE)
        if exhibits and not chunk.metadata.exhibit_number:
            chunk.metadata.exhibit_number = exhibits[0]

        # Find Bates numbers
        bates = re.findall(self.BATES_PATTERN, content)
        if bates and not chunk.metadata.bates_number:
            chunk.metadata.bates_number = bates[0]

        # Extract mentioned parties (basic name extraction)
        # This is simplified; could use NER for better results
        party_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b'
        potential_parties = re.findall(party_pattern, content)
        
        # Filter to likely party names (exclude common phrases)
        exclude = {'The Court', 'United States', 'Your Honor', 'The Defendant', 'The Plaintiff'}
        parties = [p for p in potential_parties if p not in exclude][:5]
        
        if parties:
            chunk.metadata.parties_mentioned = list(set(parties))

