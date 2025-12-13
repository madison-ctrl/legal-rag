"""Declaration chunker that preserves paragraph structure and declarant information."""

import logging
import re
from datetime import date
from typing import Optional

from ..models import ChunkMetadata, DocumentType, ProcessedChunk, ProcessedDocument
from .semantic_chunker import SemanticChunker

logger = logging.getLogger(__name__)


class DeclarationChunker(SemanticChunker):
    """
    Chunker specialized for declarations, affidavits, and sworn statements.
    
    Features:
    - Preserves paragraph numbering (¶1, 1., etc.)
    - Extracts declarant name and date
    - Keeps declarant info with all chunks
    - Links exhibit references
    - Preserves signature block context
    """

    # Declarant name patterns
    DECLARANT_PATTERNS = [
        r'I,\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+),\s+(?:hereby\s+)?declare',
        r'DECLARATION\s+OF\s+([A-Z][A-Z\s]+)',
        r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+),\s+declares?\s+(?:as follows|under penalty)',
        r'My name is\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)',
    ]

    # Paragraph numbering patterns
    PARAGRAPH_PATTERNS = [
        r'^(\d+)\.\s+',           # "1. "
        r'^¶\s*(\d+)\s*[.:]?\s*', # "¶1" or "¶ 1."
        r'^\((\d+)\)\s+',         # "(1) "
        r'^Para(?:graph)?\s+(\d+)[.:]\s*',  # "Paragraph 1:"
    ]

    # Date patterns in declarations
    DATE_PATTERNS = [
        r'Dated:\s*(.+?)(?:\n|$)',
        r'Executed\s+(?:this\s+)?(.+?)(?:\n|$)',
        r'DATED:\s*(.+?)(?:\n|$)',
    ]

    # Signature block patterns
    SIGNATURE_PATTERNS = [
        r'I declare under penalty of perjury',
        r'I certify under penalty of perjury',
        r'Executed on',
        r'DATED:',
        r'_+\s*\n\s*[A-Z]',  # Signature line followed by name
    ]

    # Exhibit reference patterns
    EXHIBIT_PATTERNS = [
        r'Exhibit\s+([A-Z0-9]+(?:-\d+)?)',
        r'Exh(?:ibit)?\.?\s*([A-Z0-9]+)',
        r'attached hereto as Exhibit\s+([A-Z0-9]+)',
        r'See\s+Exhibit\s+([A-Z0-9]+)',
    ]

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        min_paragraphs_per_chunk: int = 2,
        include_header_in_chunks: bool = True,
    ):
        """
        Initialize the declaration chunker.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks
            min_paragraphs_per_chunk: Minimum numbered paragraphs per chunk
            include_header_in_chunks: Include declarant info in each chunk
        """
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.min_paragraphs_per_chunk = min_paragraphs_per_chunk
        self.include_header_in_chunks = include_header_in_chunks

    def chunk_document(self, document: ProcessedDocument) -> list[ProcessedChunk]:
        """
        Chunk a declaration document.

        Args:
            document: ProcessedDocument containing declaration text

        Returns:
            List of ProcessedChunk with declaration metadata
        """
        text = document.raw_text
        if not text.strip():
            logger.warning(f"Empty declaration: {document.metadata.filename}")
            return []

        # Extract declaration metadata
        declarant_name = self._extract_declarant(text)
        declaration_date = self._extract_date(text)
        
        # Parse into numbered paragraphs
        paragraphs = self._parse_paragraphs(text)
        
        if not paragraphs:
            # Fall back to regular chunking if no paragraph structure
            logger.debug(f"No paragraph structure found in {document.metadata.filename}")
            return super().chunk_document(document)

        # Build header for including in chunks
        header = self._build_header(declarant_name, document.metadata.filename)
        
        # Build chunks from paragraphs
        chunks = self._build_declaration_chunks(
            paragraphs=paragraphs,
            document=document,
            declarant_name=declarant_name,
            declaration_date=declaration_date,
            header=header if self.include_header_in_chunks else None,
        )
        
        logger.info(
            f"Chunked declaration {document.metadata.filename}: "
            f"{len(paragraphs)} paragraphs → {len(chunks)} chunks"
        )
        
        return chunks

    def _extract_declarant(self, text: str) -> Optional[str]:
        """Extract the declarant's name from the declaration."""
        for pattern in self.DECLARANT_PATTERNS:
            match = re.search(pattern, text[:2000], re.IGNORECASE | re.MULTILINE)
            if match:
                name = match.group(1).strip()
                # Clean up all-caps names
                if name.isupper():
                    name = name.title()
                return name
        return None

    def _extract_date(self, text: str) -> Optional[date]:
        """Extract the declaration date."""
        from ..chunking.metadata_extractor import MetadataExtractor
        
        # Look for explicit date patterns first
        for pattern in self.DATE_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                date_str = match.group(1).strip()
                # Try to parse the date
                try:
                    extractor = MetadataExtractor()
                    parsed = extractor.extract_date(date_str)
                    if parsed:
                        return parsed
                except Exception:
                    pass
        
        return None

    def _parse_paragraphs(self, text: str) -> list[dict]:
        """
        Parse declaration into numbered paragraphs.

        Returns list of dicts with paragraph_number and content.
        """
        paragraphs = []
        
        # Split into lines/blocks
        lines = text.split('\n')
        current_para = None
        current_content = []
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                if current_content:
                    current_content.append("")
                continue
            
            # Check if this starts a new numbered paragraph
            para_num = None
            remaining_text = line_stripped
            
            for pattern in self.PARAGRAPH_PATTERNS:
                match = re.match(pattern, line_stripped)
                if match:
                    para_num = int(match.group(1))
                    remaining_text = line_stripped[match.end():].strip()
                    break
            
            if para_num is not None:
                # Save previous paragraph
                if current_para is not None and current_content:
                    paragraphs.append({
                        "paragraph_number": current_para,
                        "content": '\n'.join(current_content).strip(),
                    })
                
                current_para = para_num
                current_content = [remaining_text] if remaining_text else []
            else:
                # Continue current paragraph
                if current_para is not None:
                    current_content.append(line_stripped)
                else:
                    # Before first numbered paragraph (preamble)
                    pass
        
        # Don't forget last paragraph
        if current_para is not None and current_content:
            paragraphs.append({
                "paragraph_number": current_para,
                "content": '\n'.join(current_content).strip(),
            })
        
        return paragraphs

    def _build_header(self, declarant_name: Optional[str], filename: str) -> str:
        """Build a header to include in each chunk."""
        if declarant_name:
            return f"DECLARATION OF {declarant_name.upper()}"
        return f"DECLARATION ({filename})"

    def _build_declaration_chunks(
        self,
        paragraphs: list[dict],
        document: ProcessedDocument,
        declarant_name: Optional[str],
        declaration_date: Optional[date],
        header: Optional[str],
    ) -> list[ProcessedChunk]:
        """Build chunks from parsed paragraphs."""
        chunks = []
        chunk_index = 0
        
        current_paragraphs = []
        current_tokens = 0
        header_tokens = self._count_tokens(header + "\n\n") if header else 0
        effective_size = self.chunk_size - header_tokens
        
        for para in paragraphs:
            para_text = f"¶{para['paragraph_number']}. {para['content']}"
            para_tokens = self._count_tokens(para_text)
            
            # If single paragraph exceeds chunk size, split it
            if para_tokens > effective_size:
                # Flush current buffer
                if current_paragraphs:
                    chunk = self._create_para_chunk(
                        paragraphs=current_paragraphs,
                        document=document,
                        declarant_name=declarant_name,
                        declaration_date=declaration_date,
                        header=header,
                        chunk_index=chunk_index,
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_paragraphs = []
                    current_tokens = 0
                
                # Split large paragraph
                para_chunks = self._split_section(
                    para['content'], 
                    f"¶{para['paragraph_number']}."
                )
                for pc in para_chunks:
                    chunk_meta = self._create_chunk_metadata(
                        para_numbers=[para['paragraph_number']],
                        document=document,
                        declarant_name=declarant_name,
                        declaration_date=declaration_date,
                        chunk_index=chunk_index,
                    )
                    
                    content = f"{header}\n\n{pc}" if header else pc
                    chunk = ProcessedChunk(
                        content=content,
                        metadata=chunk_meta,
                        token_count=self._count_tokens(content),
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                continue
            
            # Check if adding this paragraph exceeds limit
            if (current_tokens + para_tokens > effective_size and 
                len(current_paragraphs) >= self.min_paragraphs_per_chunk):
                # Create chunk from current buffer
                chunk = self._create_para_chunk(
                    paragraphs=current_paragraphs,
                    document=document,
                    declarant_name=declarant_name,
                    declaration_date=declaration_date,
                    header=header,
                    chunk_index=chunk_index,
                )
                chunks.append(chunk)
                chunk_index += 1
                current_paragraphs = []
                current_tokens = 0
            
            current_paragraphs.append(para)
            current_tokens += para_tokens
        
        # Flush remaining
        if current_paragraphs:
            chunk = self._create_para_chunk(
                paragraphs=current_paragraphs,
                document=document,
                declarant_name=declarant_name,
                declaration_date=declaration_date,
                header=header,
                chunk_index=chunk_index,
            )
            chunks.append(chunk)
        
        # Update total chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total
        
        return chunks

    def _create_para_chunk(
        self,
        paragraphs: list[dict],
        document: ProcessedDocument,
        declarant_name: Optional[str],
        declaration_date: Optional[date],
        header: Optional[str],
        chunk_index: int,
    ) -> ProcessedChunk:
        """Create a chunk from paragraphs."""
        # Format paragraphs
        para_texts = [
            f"¶{p['paragraph_number']}. {p['content']}"
            for p in paragraphs
        ]
        body = "\n\n".join(para_texts)
        
        content = f"{header}\n\n{body}" if header else body
        
        # Extract exhibit references
        exhibit_refs = []
        for pattern in self.EXHIBIT_PATTERNS:
            for match in re.finditer(pattern, content, re.IGNORECASE):
                exhibit_refs.append(f"Exhibit {match.group(1)}")
        
        para_numbers = [p['paragraph_number'] for p in paragraphs]
        
        metadata = self._create_chunk_metadata(
            para_numbers=para_numbers,
            document=document,
            declarant_name=declarant_name,
            declaration_date=declaration_date,
            chunk_index=chunk_index,
            exhibit_refs=exhibit_refs,
        )
        
        return ProcessedChunk(
            content=content,
            metadata=metadata,
            token_count=self._count_tokens(content),
        )

    def _create_chunk_metadata(
        self,
        para_numbers: list[int],
        document: ProcessedDocument,
        declarant_name: Optional[str],
        declaration_date: Optional[date],
        chunk_index: int,
        exhibit_refs: list[str] = None,
    ) -> ChunkMetadata:
        """Create metadata for declaration chunk."""
        # Determine section title from paragraph range
        if para_numbers:
            if len(para_numbers) == 1:
                section = f"¶{para_numbers[0]}"
            else:
                section = f"¶¶{min(para_numbers)}-{max(para_numbers)}"
        else:
            section = None
        
        return ChunkMetadata(
            parent_doc_id=document.metadata.doc_id,
            chunk_index=chunk_index,
            total_chunks=0,  # Updated later
            filename=document.metadata.filename,
            file_type=document.metadata.file_type,
            case_id=document.metadata.case_id,
            case_name=document.metadata.case_name,
            doc_type=document.metadata.doc_type,
            document_date=declaration_date or document.metadata.document_date,
            confidentiality=document.metadata.confidentiality,
            tags=document.metadata.tags.copy(),
            content_type="declaration_paragraph",
            section_title=section,
            # Declaration-specific fields
            declarant_name=declarant_name,
            paragraph_number=para_numbers[0] if para_numbers else None,
            parties_mentioned=[declarant_name] if declarant_name else [],
            exhibit_number=exhibit_refs[0] if exhibit_refs else None,
        )

