"""Semantic chunker that preserves meaning and context."""

import logging
import re
from typing import Optional

import tiktoken

from ..config import settings
from ..models import ChunkMetadata, ProcessedChunk, ProcessedDocument

logger = logging.getLogger(__name__)


class SemanticChunker:
    """
    Chunks documents semantically while preserving context.
    
    Features:
    - Respects paragraph and sentence boundaries
    - Maintains overlap for context continuity
    - Token-aware sizing
    - Preserves section headers
    """

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        encoding_name: str = "cl100k_base",  # GPT-4 / text-embedding-3 encoding
    ):
        """
        Initialize the semantic chunker.

        Args:
            chunk_size: Target chunk size in tokens (default from settings)
            chunk_overlap: Overlap between chunks in tokens (default from settings)
            encoding_name: Tiktoken encoding to use for counting
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def chunk_document(self, document: ProcessedDocument) -> list[ProcessedChunk]:
        """
        Chunk a processed document into semantic units.

        Args:
            document: ProcessedDocument with raw_text

        Returns:
            List of ProcessedChunk objects ready for embedding
        """
        text = document.raw_text
        if not text.strip():
            logger.warning(f"Empty document: {document.metadata.filename}")
            return []

        # Split into semantic units (paragraphs/sections)
        sections = self._split_into_sections(text)
        
        # Build chunks from sections
        chunks = self._build_chunks(sections, document)
        
        logger.info(
            f"Chunked {document.metadata.filename}: "
            f"{len(chunks)} chunks from {self._count_tokens(text)} tokens"
        )
        
        return chunks

    def _split_into_sections(self, text: str) -> list[dict]:
        """
        Split text into sections with headers and content.
        
        Returns list of dicts with 'header' and 'content' keys.
        """
        sections = []
        
        # Pattern for section headers (various formats)
        header_patterns = [
            r'^(#{1,6})\s+(.+)$',  # Markdown headers
            r'^([A-Z][A-Z\s]{2,}[A-Z])$',  # ALL CAPS HEADERS
            r'^(\d+\.)\s+(.+)$',  # Numbered sections
            r'^(Section\s+\d+[.:])(.*)$',  # "Section X:" format
            r'^\[Page\s+\d+\]',  # Page markers
        ]
        
        combined_pattern = '|'.join(f'({p})' for p in header_patterns)
        
        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)
        
        current_header = None
        current_content = []
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Check if this paragraph is a header
            is_header = False
            for pattern in header_patterns:
                if re.match(pattern, para, re.MULTILINE):
                    # Save previous section
                    if current_content:
                        sections.append({
                            'header': current_header,
                            'content': '\n\n'.join(current_content),
                        })
                        current_content = []
                    
                    current_header = para
                    is_header = True
                    break
            
            if not is_header:
                current_content.append(para)
        
        # Don't forget the last section
        if current_content:
            sections.append({
                'header': current_header,
                'content': '\n\n'.join(current_content),
            })
        
        # If no sections found, treat entire text as one section
        if not sections:
            sections = [{'header': None, 'content': text}]
        
        return sections

    def _build_chunks(
        self,
        sections: list[dict],
        document: ProcessedDocument,
    ) -> list[ProcessedChunk]:
        """Build chunks from sections with overlap."""
        chunks = []
        chunk_index = 0
        
        for section in sections:
            header = section['header']
            content = section['content']
            
            if not content.strip():
                continue
            
            # Split large sections into smaller chunks
            section_chunks = self._split_section(content, header)
            
            for chunk_text in section_chunks:
                # Create chunk metadata
                chunk_meta = ChunkMetadata(
                    parent_doc_id=document.metadata.doc_id,
                    chunk_index=chunk_index,
                    total_chunks=0,  # Will update after all chunks created
                    filename=document.metadata.filename,
                    file_type=document.metadata.file_type,
                    case_id=document.metadata.case_id,
                    case_name=document.metadata.case_name,
                    doc_type=document.metadata.doc_type,
                    document_date=document.metadata.document_date,
                    exhibit_number=document.metadata.exhibit_number,
                    bates_number=document.metadata.bates_number,
                    confidentiality=document.metadata.confidentiality,
                    tags=document.metadata.tags.copy(),
                    section_title=header,
                    content_type="text",
                )
                
                # Detect page numbers in chunk
                page_matches = re.findall(r'\[Page\s+(\d+)\]', chunk_text)
                if page_matches:
                    chunk_meta.page_numbers = [int(p) for p in page_matches]
                    chunk_meta.page_number = chunk_meta.page_numbers[0]
                
                chunk = ProcessedChunk(
                    content=chunk_text,
                    metadata=chunk_meta,
                    token_count=self._count_tokens(chunk_text),
                )
                
                chunks.append(chunk)
                chunk_index += 1
        
        # Update total_chunks count
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total
        
        return chunks

    def _split_section(self, content: str, header: Optional[str] = None) -> list[str]:
        """
        Split a section into chunks of appropriate size.
        
        Preserves sentence boundaries and adds overlap.
        """
        tokens = self._count_tokens(content)
        
        # If content fits in one chunk, return as-is
        if tokens <= self.chunk_size:
            if header:
                return [f"{header}\n\n{content}"]
            return [content]
        
        # Split into sentences
        sentences = self._split_sentences(content)
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        header_tokens = self._count_tokens(header + "\n\n") if header else 0
        effective_size = self.chunk_size - header_tokens
        
        for sentence in sentences:
            sentence_tokens = self._count_tokens(sentence)
            
            # If single sentence exceeds chunk size, split it
            if sentence_tokens > effective_size:
                # Save current chunk
                if current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    if header:
                        chunk_text = f"{header}\n\n{chunk_text}"
                    chunks.append(chunk_text)
                    current_chunk = []
                    current_tokens = 0
                
                # Split long sentence by words
                words = sentence.split()
                word_chunk = []
                word_tokens = 0
                
                for word in words:
                    wt = self._count_tokens(word + ' ')
                    if word_tokens + wt > effective_size and word_chunk:
                        chunk_text = ' '.join(word_chunk)
                        if header:
                            chunk_text = f"{header}\n\n{chunk_text}"
                        chunks.append(chunk_text)
                        word_chunk = []
                        word_tokens = 0
                    word_chunk.append(word)
                    word_tokens += wt
                
                if word_chunk:
                    current_chunk = word_chunk
                    current_tokens = word_tokens
                continue
            
            # Check if adding sentence exceeds limit
            if current_tokens + sentence_tokens > effective_size and current_chunk:
                # Save current chunk
                chunk_text = ' '.join(current_chunk)
                if header:
                    chunk_text = f"{header}\n\n{chunk_text}"
                chunks.append(chunk_text)
                
                # Start new chunk with overlap
                overlap_sentences = self._get_overlap_sentences(
                    current_chunk, self.chunk_overlap
                )
                current_chunk = overlap_sentences
                current_tokens = self._count_tokens(' '.join(current_chunk))
            
            current_chunk.append(sentence)
            current_tokens += sentence_tokens
        
        # Don't forget last chunk
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            if header:
                chunk_text = f"{header}\n\n{chunk_text}"
            chunks.append(chunk_text)
        
        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        # Simple sentence splitting (handles common cases)
        # More sophisticated: use spacy or nltk
        
        # Handle common abbreviations
        text = re.sub(r'(\b(?:Mr|Mrs|Ms|Dr|Jr|Sr|vs|etc|e\.g|i\.e))\. ', r'\1<PERIOD> ', text)
        
        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Restore periods in abbreviations
        sentences = [s.replace('<PERIOD>', '.') for s in sentences]
        
        return [s.strip() for s in sentences if s.strip()]

    def _get_overlap_sentences(self, sentences: list[str], target_tokens: int) -> list[str]:
        """Get sentences from end of list for overlap."""
        overlap = []
        tokens = 0
        
        for sentence in reversed(sentences):
            sentence_tokens = self._count_tokens(sentence)
            if tokens + sentence_tokens > target_tokens:
                break
            overlap.insert(0, sentence)
            tokens += sentence_tokens
        
        return overlap

    def _count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken."""
        if not text:
            return 0
        return len(self.encoding.encode(text))

    def chunk_text(self, text: str, metadata: Optional[dict] = None) -> list[dict]:
        """
        Simple interface to chunk raw text.
        
        Returns list of dicts with 'content' and 'token_count'.
        """
        sections = self._split_into_sections(text)
        
        results = []
        for section in sections:
            chunks = self._split_section(section['content'], section['header'])
            for chunk in chunks:
                results.append({
                    'content': chunk,
                    'token_count': self._count_tokens(chunk),
                    'header': section['header'],
                    **(metadata or {}),
                })
        
        return results

