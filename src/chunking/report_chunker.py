"""Government report chunker for section hierarchy and data extraction."""

import logging
import re
from typing import Optional

from ..config import AGENCIES, PROGRAMS, STATE_AGENCIES
from ..models import ChunkMetadata, DocumentCategory, DocumentType, ProcessedChunk, ProcessedDocument
from .semantic_chunker import SemanticChunker

logger = logging.getLogger(__name__)


class GovernmentReportChunker(SemanticChunker):
    """
    Chunker specialized for government reports and agency documents.
    
    Features:
    - Preserves section hierarchy (Executive Summary → Findings → Recommendations)
    - Extracts statistics, figures, and data
    - Maintains footnote/endnote references
    - Identifies agency source and report period
    - Extracts program references
    """

    # Section header patterns (hierarchical)
    SECTION_PATTERNS = [
        # Major sections (Executive Summary, Introduction, etc.)
        r'^(EXECUTIVE\s+SUMMARY|INTRODUCTION|BACKGROUND|FINDINGS|RECOMMENDATIONS|CONCLUSION|APPENDIX)[\s:]*$',
        # Roman numeral sections
        r'^([IVX]+)\.\s+(.+)$',
        # Numbered sections
        r'^(\d+)\.\s+(.+)$',
        r'^(\d+\.\d+)\s+(.+)$',
        # Letter sections
        r'^([A-Z])\.\s+(.+)$',
        # Markdown-style headers
        r'^(#{1,4})\s+(.+)$',
        # ALL CAPS headers
        r'^([A-Z][A-Z\s]{4,})$',
    ]

    # Report period patterns
    PERIOD_PATTERNS = [
        r'Fiscal\s+Year\s+(\d{4}(?:-\d{2,4})?)',
        r'FY\s*(\d{4}(?:-\d{2,4})?)',
        r'(\d{4})\s+Annual\s+Report',
        r'Quarter\s+(\d)\s*[,\s]+(\d{4})',
        r'Q(\d)\s+(\d{4})',
        r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})',
    ]

    # Statistics patterns
    STAT_PATTERNS = [
        r'\$[\d,]+(?:\.\d{2})?(?:\s*(?:million|billion))?',  # Dollar amounts
        r'\d+(?:,\d{3})*(?:\.\d+)?%',  # Percentages
        r'\d+(?:,\d{3})+',  # Large numbers
    ]

    # Table indicators
    TABLE_PATTERNS = [
        r'^Table\s+\d+[.:]\s*',
        r'^Figure\s+\d+[.:]\s*',
        r'\|.*\|.*\|',  # Pipe-delimited tables
    ]

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        preserve_section_context: bool = True,
        extract_statistics: bool = True,
    ):
        """
        Initialize the government report chunker.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks
            preserve_section_context: Include section headers in chunks
            extract_statistics: Flag statistical content in metadata
        """
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.preserve_section_context = preserve_section_context
        self.extract_statistics = extract_statistics
        
        # Build agency detection pattern
        all_agencies = AGENCIES + STATE_AGENCIES
        self.agency_pattern = re.compile(
            r'\b(' + '|'.join(re.escape(a) for a in all_agencies) + r')\b',
            re.IGNORECASE
        )
        
        # Build program detection pattern
        self.program_pattern = re.compile(
            r'\b(' + '|'.join(re.escape(p) for p in PROGRAMS) + r')\b',
            re.IGNORECASE
        )

    def chunk_document(self, document: ProcessedDocument) -> list[ProcessedChunk]:
        """
        Chunk a government report.

        Args:
            document: ProcessedDocument containing report text

        Returns:
            List of ProcessedChunk with report metadata
        """
        text = document.raw_text
        if not text.strip():
            logger.warning(f"Empty report: {document.metadata.filename}")
            return []

        # Extract report-level metadata
        agency_source = self._extract_agency(text)
        report_period = self._extract_period(text)
        programs = self._extract_programs(text)
        
        # Parse into sections
        sections = self._parse_sections(text)
        
        if not sections:
            # Fall back to regular chunking
            logger.debug(f"No section structure found in {document.metadata.filename}")
            return super().chunk_document(document)

        # Build chunks from sections
        chunks = self._build_report_chunks(
            sections=sections,
            document=document,
            agency_source=agency_source,
            report_period=report_period,
            programs=programs,
        )
        
        logger.info(
            f"Chunked report {document.metadata.filename}: "
            f"{len(sections)} sections → {len(chunks)} chunks"
        )
        
        return chunks

    def _extract_agency(self, text: str) -> Optional[str]:
        """Extract the primary agency source from the report."""
        # Check header area
        header = text[:2000]
        
        matches = self.agency_pattern.findall(header)
        if matches:
            # Return most common or first
            return matches[0]
        
        return None

    def _extract_period(self, text: str) -> Optional[str]:
        """Extract the report period."""
        header = text[:1500]
        
        for pattern in self.PERIOD_PATTERNS:
            match = re.search(pattern, header, re.IGNORECASE)
            if match:
                groups = match.groups()
                if len(groups) == 1:
                    return groups[0]
                else:
                    return ' '.join(str(g) for g in groups if g)
        
        return None

    def _extract_programs(self, text: str) -> list[str]:
        """Extract program references from the report."""
        matches = self.program_pattern.findall(text)
        # Deduplicate while preserving order
        seen = set()
        programs = []
        for m in matches:
            if m.lower() not in seen:
                seen.add(m.lower())
                programs.append(m)
        return programs[:10]  # Limit

    def _parse_sections(self, text: str) -> list[dict]:
        """
        Parse report into hierarchical sections.

        Returns list of dicts with level, title, and content.
        """
        sections = []
        lines = text.split('\n')
        
        current_section = {
            "level": 0,
            "title": None,
            "content": [],
        }
        
        for line in lines:
            line_stripped = line.strip()
            if not line_stripped:
                current_section["content"].append("")
                continue
            
            # Check if this is a section header
            section_info = self._detect_section_header(line_stripped)
            
            if section_info:
                # Save previous section
                if current_section["content"] or current_section["title"]:
                    sections.append({
                        "level": current_section["level"],
                        "title": current_section["title"],
                        "content": '\n'.join(current_section["content"]).strip(),
                    })
                
                current_section = {
                    "level": section_info["level"],
                    "title": section_info["title"],
                    "content": [],
                }
            else:
                current_section["content"].append(line_stripped)
        
        # Don't forget last section
        if current_section["content"] or current_section["title"]:
            sections.append({
                "level": current_section["level"],
                "title": current_section["title"],
                "content": '\n'.join(current_section["content"]).strip(),
            })
        
        return sections

    def _detect_section_header(self, line: str) -> Optional[dict]:
        """
        Detect if a line is a section header.

        Returns dict with level and title, or None.
        """
        # Major sections (level 1)
        if re.match(self.SECTION_PATTERNS[0], line, re.IGNORECASE):
            return {"level": 1, "title": line}
        
        # Roman numerals (level 2)
        match = re.match(self.SECTION_PATTERNS[1], line)
        if match:
            return {"level": 2, "title": f"{match.group(1)}. {match.group(2)}"}
        
        # Numbered major sections (level 2)
        match = re.match(self.SECTION_PATTERNS[2], line)
        if match and len(line) < 100:  # Avoid matching regular numbered lists
            return {"level": 2, "title": f"{match.group(1)}. {match.group(2)}"}
        
        # Sub-sections (level 3)
        match = re.match(self.SECTION_PATTERNS[3], line)
        if match:
            return {"level": 3, "title": f"{match.group(1)} {match.group(2)}"}
        
        # Letter sections (level 3)
        match = re.match(self.SECTION_PATTERNS[4], line)
        if match and len(line) < 80:
            return {"level": 3, "title": f"{match.group(1)}. {match.group(2)}"}
        
        # Markdown headers
        match = re.match(self.SECTION_PATTERNS[5], line)
        if match:
            level = len(match.group(1))
            return {"level": level, "title": match.group(2)}
        
        # ALL CAPS headers (but not too long)
        if re.match(self.SECTION_PATTERNS[6], line) and len(line) < 60:
            return {"level": 2, "title": line}
        
        return None

    def _build_report_chunks(
        self,
        sections: list[dict],
        document: ProcessedDocument,
        agency_source: Optional[str],
        report_period: Optional[str],
        programs: list[str],
    ) -> list[ProcessedChunk]:
        """Build chunks from parsed sections."""
        chunks = []
        chunk_index = 0
        
        for section in sections:
            section_title = section["title"]
            content = section["content"]
            
            if not content.strip():
                continue
            
            # Check if section fits in one chunk
            full_text = f"{section_title}\n\n{content}" if section_title else content
            tokens = self._count_tokens(full_text)
            
            if tokens <= self.chunk_size:
                # Single chunk for section
                chunk = self._create_report_chunk(
                    text=full_text,
                    section_title=section_title,
                    document=document,
                    agency_source=agency_source,
                    report_period=report_period,
                    programs=programs,
                    chunk_index=chunk_index,
                )
                chunks.append(chunk)
                chunk_index += 1
            else:
                # Split section
                section_chunks = self._split_section(content, section_title)
                for sc in section_chunks:
                    chunk = self._create_report_chunk(
                        text=sc,
                        section_title=section_title,
                        document=document,
                        agency_source=agency_source,
                        report_period=report_period,
                        programs=programs,
                        chunk_index=chunk_index,
                    )
                    chunks.append(chunk)
                    chunk_index += 1
        
        # Update total chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total
        
        return chunks

    def _create_report_chunk(
        self,
        text: str,
        section_title: Optional[str],
        document: ProcessedDocument,
        agency_source: Optional[str],
        report_period: Optional[str],
        programs: list[str],
        chunk_index: int,
    ) -> ProcessedChunk:
        """Create a chunk from report section."""
        # Extract any statistics from this chunk
        has_stats = bool(re.search('|'.join(self.STAT_PATTERNS), text))
        has_table = bool(re.search('|'.join(self.TABLE_PATTERNS), text, re.MULTILINE))
        
        # Extract local agency mentions
        local_agencies = self.agency_pattern.findall(text)
        
        # Determine content type
        if has_table:
            content_type = "table"
        elif has_stats:
            content_type = "text"  # Could be "statistics" if we add that
        else:
            content_type = "text"
        
        metadata = ChunkMetadata(
            parent_doc_id=document.metadata.doc_id,
            chunk_index=chunk_index,
            total_chunks=0,
            filename=document.metadata.filename,
            file_type=document.metadata.file_type,
            case_id=document.metadata.case_id,
            case_name=document.metadata.case_name,
            doc_type=document.metadata.doc_type,
            doc_category=DocumentCategory.GOVERNMENT_REPORT,
            document_date=document.metadata.document_date,
            confidentiality=document.metadata.confidentiality,
            tags=document.metadata.tags.copy(),
            content_type=content_type,
            section_title=section_title,
            # Report-specific fields
            agency_source=agency_source,
            report_period=report_period,
            programs_referenced=programs,
            entities_mentioned=list(set(local_agencies))[:5],
        )
        
        return ProcessedChunk(
            content=text,
            metadata=metadata,
            token_count=self._count_tokens(text),
        )


class MeetingMinutesChunker(GovernmentReportChunker):
    """
    Specialized chunker for meeting minutes and hearing transcripts.
    
    Additional features:
    - Preserves speaker attribution
    - Keeps motions with votes
    - Links agenda items to discussion
    """

    # Speaker patterns
    SPEAKER_PATTERNS = [
        r'^([A-Z][A-Z\s]+):\s*',  # "COUNCILMEMBER SMITH:"
        r'^((?:Council)?member\s+[A-Z][a-z]+):\s*',
        r'^(Commissioner\s+[A-Z][a-z]+):\s*',
        r'^(Chair(?:man|woman|person)?\s*[A-Z][a-z]*):\s*',
        r'^(Mr\.|Mrs\.|Ms\.)\s+([A-Z][a-z]+):\s*',
    ]

    # Motion patterns
    MOTION_PATTERNS = [
        r'moved\s+(?:and\s+seconded\s+)?(?:to|that)',
        r'motion\s+(?:to|that|was)',
        r'seconded\s+(?:the\s+)?motion',
        r'vote:\s*(\d+)-(\d+)',
        r'passed\s+unanimously',
        r'motion\s+(?:carried|failed)',
    ]

    def _parse_sections(self, text: str) -> list[dict]:
        """Parse meeting minutes into agenda items and discussion."""
        # First try parent parsing
        sections = super()._parse_sections(text)
        
        # Enhance with speaker detection
        for section in sections:
            speakers = self._extract_speakers(section["content"])
            if speakers:
                section["speakers"] = speakers
            
            # Check for motions
            if any(re.search(p, section["content"], re.IGNORECASE) for p in self.MOTION_PATTERNS):
                section["has_motion"] = True
        
        return sections

    def _extract_speakers(self, text: str) -> list[str]:
        """Extract speaker names from discussion text."""
        speakers = set()
        for pattern in self.SPEAKER_PATTERNS:
            for match in re.finditer(pattern, text, re.MULTILINE):
                speaker = match.group(1).strip()
                if speaker:
                    speakers.add(speaker)
        return list(speakers)

