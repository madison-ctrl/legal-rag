"""Email chunker that preserves thread structure and extracts metadata."""

import logging
import re
from typing import Optional

from ..models import ChunkMetadata, DocumentType, ProcessedChunk, ProcessedDocument
from .semantic_chunker import SemanticChunker

logger = logging.getLogger(__name__)


class EmailChunker(SemanticChunker):
    """
    Chunker specialized for email documents.
    
    Features:
    - Preserves email threads together when possible
    - Extracts sender, recipients, date, subject
    - Handles forwarded chains and replies
    - Keeps email headers with body content
    """

    # Email header patterns
    FROM_PATTERN = r'^From:\s*(.+?)(?:\n|$)'
    TO_PATTERN = r'^To:\s*(.+?)(?:\n|$)'
    CC_PATTERN = r'^[Cc][Cc]:\s*(.+?)(?:\n|$)'
    DATE_PATTERN = r'^Date:\s*(.+?)(?:\n|$)'
    SUBJECT_PATTERN = r'^Subject:\s*(.+?)(?:\n|$)'
    
    # Thread separators
    FORWARD_PATTERNS = [
        r'-{3,}\s*Forwarded message\s*-{3,}',
        r'-{3,}\s*Original Message\s*-{3,}',
        r'Begin forwarded message:',
        r'>{3,}',
    ]
    
    REPLY_PATTERNS = [
        r'^On\s+.+wrote:$',
        r'^From:\s+.+\nSent:\s+.+\nTo:\s+.+\nSubject:\s+',
    ]

    def __init__(
        self,
        chunk_size: int = None,
        chunk_overlap: int = None,
        preserve_threads: bool = True,
        max_emails_per_chunk: int = 3,
    ):
        """
        Initialize the email chunker.

        Args:
            chunk_size: Target chunk size in tokens
            chunk_overlap: Overlap between chunks
            preserve_threads: Keep related emails together
            max_emails_per_chunk: Maximum emails in a single chunk
        """
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.preserve_threads = preserve_threads
        self.max_emails_per_chunk = max_emails_per_chunk

    def chunk_document(self, document: ProcessedDocument) -> list[ProcessedChunk]:
        """
        Chunk an email document.

        Args:
            document: ProcessedDocument containing email text

        Returns:
            List of ProcessedChunk with email metadata
        """
        text = document.raw_text
        if not text.strip():
            logger.warning(f"Empty email document: {document.metadata.filename}")
            return []

        # Parse email(s) from the document
        emails = self._parse_email_chain(text)
        
        if not emails:
            # Fall back to regular chunking if no email structure detected
            return super().chunk_document(document)

        # Build chunks from emails
        chunks = self._build_email_chunks(emails, document)
        
        logger.info(
            f"Chunked email {document.metadata.filename}: "
            f"{len(emails)} emails → {len(chunks)} chunks"
        )
        
        return chunks

    def _parse_email_chain(self, text: str) -> list[dict]:
        """
        Parse email text into individual emails.

        Returns list of dicts with email metadata and body.
        """
        emails = []
        
        # Try to split by forward/reply markers
        parts = self._split_email_chain(text)
        
        for part in parts:
            email_data = self._extract_email_parts(part)
            if email_data.get("body") or email_data.get("subject"):
                emails.append(email_data)
        
        # If no structure found, treat as single email
        if not emails:
            email_data = self._extract_email_parts(text)
            if email_data.get("body"):
                emails.append(email_data)
        
        return emails

    def _split_email_chain(self, text: str) -> list[str]:
        """Split email chain into individual messages."""
        # Combine all separator patterns
        separators = self.FORWARD_PATTERNS + self.REPLY_PATTERNS
        combined_pattern = '|'.join(f'({p})' for p in separators)
        
        # Split on separators but keep the separator with the following text
        parts = re.split(combined_pattern, text, flags=re.MULTILINE | re.IGNORECASE)
        
        # Filter out None and empty parts, recombine separators with content
        result = []
        current = ""
        
        for part in parts:
            if part is None:
                continue
            part = part.strip()
            if not part:
                continue
            
            # Check if this is a separator
            is_separator = any(re.match(p, part, re.IGNORECASE) for p in separators)
            
            if is_separator:
                if current:
                    result.append(current)
                current = part + "\n"
            else:
                current += part + "\n"
        
        if current:
            result.append(current)
        
        return result if result else [text]

    def _extract_email_parts(self, text: str) -> dict:
        """Extract email headers and body from text."""
        email_data = {
            "sender": None,
            "recipients": [],
            "cc": [],
            "date": None,
            "subject": None,
            "body": "",
            "raw": text,
        }
        
        # Extract From
        from_match = re.search(self.FROM_PATTERN, text, re.MULTILINE | re.IGNORECASE)
        if from_match:
            email_data["sender"] = from_match.group(1).strip()
        
        # Extract To
        to_match = re.search(self.TO_PATTERN, text, re.MULTILINE | re.IGNORECASE)
        if to_match:
            recipients = to_match.group(1).strip()
            email_data["recipients"] = [r.strip() for r in recipients.split(",")]
        
        # Extract CC
        cc_match = re.search(self.CC_PATTERN, text, re.MULTILINE)
        if cc_match:
            cc = cc_match.group(1).strip()
            email_data["cc"] = [c.strip() for c in cc.split(",")]
        
        # Extract Date
        date_match = re.search(self.DATE_PATTERN, text, re.MULTILINE | re.IGNORECASE)
        if date_match:
            email_data["date"] = date_match.group(1).strip()
        
        # Extract Subject
        subject_match = re.search(self.SUBJECT_PATTERN, text, re.MULTILINE | re.IGNORECASE)
        if subject_match:
            email_data["subject"] = subject_match.group(1).strip()
        
        # Extract body (everything after headers)
        # Try to find where headers end
        header_end = 0
        for pattern in [self.FROM_PATTERN, self.TO_PATTERN, self.CC_PATTERN, 
                       self.DATE_PATTERN, self.SUBJECT_PATTERN]:
            match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
            if match:
                header_end = max(header_end, match.end())
        
        if header_end > 0:
            email_data["body"] = text[header_end:].strip()
        else:
            email_data["body"] = text.strip()
        
        return email_data

    def _build_email_chunks(
        self,
        emails: list[dict],
        document: ProcessedDocument,
    ) -> list[ProcessedChunk]:
        """Build chunks from parsed emails."""
        chunks = []
        chunk_index = 0
        
        if self.preserve_threads and len(emails) <= self.max_emails_per_chunk:
            # Keep entire thread as one chunk if small enough
            combined_text = self._format_email_thread(emails)
            if self._count_tokens(combined_text) <= self.chunk_size:
                chunk = self._create_email_chunk(
                    emails=emails,
                    text=combined_text,
                    document=document,
                    chunk_index=0,
                    total_chunks=1,
                )
                return [chunk]
        
        # Process emails individually or in groups
        current_emails = []
        current_tokens = 0
        
        for email in emails:
            email_text = self._format_single_email(email)
            email_tokens = self._count_tokens(email_text)
            
            # If single email exceeds chunk size, split it
            if email_tokens > self.chunk_size:
                # Flush current buffer
                if current_emails:
                    chunk = self._create_email_chunk(
                        emails=current_emails,
                        text=self._format_email_thread(current_emails),
                        document=document,
                        chunk_index=chunk_index,
                        total_chunks=0,
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_emails = []
                    current_tokens = 0
                
                # Split large email
                body_chunks = self._split_section(email["body"], f"Email: {email.get('subject', 'No Subject')}")
                for body_chunk in body_chunks:
                    chunk_meta = self._create_chunk_metadata(
                        [email], document, chunk_index, 0
                    )
                    chunk = ProcessedChunk(
                        content=body_chunk,
                        metadata=chunk_meta,
                        token_count=self._count_tokens(body_chunk),
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                continue
            
            # Check if adding this email exceeds limit
            if (current_tokens + email_tokens > self.chunk_size and current_emails) or \
               len(current_emails) >= self.max_emails_per_chunk:
                # Create chunk from current buffer
                chunk = self._create_email_chunk(
                    emails=current_emails,
                    text=self._format_email_thread(current_emails),
                    document=document,
                    chunk_index=chunk_index,
                    total_chunks=0,
                )
                chunks.append(chunk)
                chunk_index += 1
                current_emails = []
                current_tokens = 0
            
            current_emails.append(email)
            current_tokens += email_tokens
        
        # Flush remaining
        if current_emails:
            chunk = self._create_email_chunk(
                emails=current_emails,
                text=self._format_email_thread(current_emails),
                document=document,
                chunk_index=chunk_index,
                total_chunks=0,
            )
            chunks.append(chunk)
        
        # Update total chunks
        total = len(chunks)
        for chunk in chunks:
            chunk.metadata.total_chunks = total
        
        return chunks

    def _format_single_email(self, email: dict) -> str:
        """Format a single email with headers."""
        lines = []
        
        if email.get("sender"):
            lines.append(f"From: {email['sender']}")
        if email.get("recipients"):
            lines.append(f"To: {', '.join(email['recipients'])}")
        if email.get("cc"):
            lines.append(f"CC: {', '.join(email['cc'])}")
        if email.get("date"):
            lines.append(f"Date: {email['date']}")
        if email.get("subject"):
            lines.append(f"Subject: {email['subject']}")
        
        lines.append("")  # Separator
        lines.append(email.get("body", ""))
        
        return "\n".join(lines)

    def _format_email_thread(self, emails: list[dict]) -> str:
        """Format multiple emails as a thread."""
        parts = []
        for i, email in enumerate(emails):
            if i > 0:
                parts.append("\n---\n")
            parts.append(self._format_single_email(email))
        return "\n".join(parts)

    def _create_email_chunk(
        self,
        emails: list[dict],
        text: str,
        document: ProcessedDocument,
        chunk_index: int,
        total_chunks: int,
    ) -> ProcessedChunk:
        """Create a chunk from email(s)."""
        metadata = self._create_chunk_metadata(emails, document, chunk_index, total_chunks)
        
        return ProcessedChunk(
            content=text,
            metadata=metadata,
            token_count=self._count_tokens(text),
        )

    def _create_chunk_metadata(
        self,
        emails: list[dict],
        document: ProcessedDocument,
        chunk_index: int,
        total_chunks: int,
    ) -> ChunkMetadata:
        """Create metadata for email chunk."""
        # Aggregate metadata from all emails in chunk
        senders = [e.get("sender") for e in emails if e.get("sender")]
        recipients = []
        for e in emails:
            recipients.extend(e.get("recipients", []))
        
        subjects = [e.get("subject") for e in emails if e.get("subject")]
        
        return ChunkMetadata(
            parent_doc_id=document.metadata.doc_id,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            filename=document.metadata.filename,
            file_type=document.metadata.file_type,
            case_id=document.metadata.case_id,
            case_name=document.metadata.case_name,
            doc_type=DocumentType.EMAIL,
            document_date=document.metadata.document_date,
            confidentiality=document.metadata.confidentiality,
            tags=document.metadata.tags.copy(),
            content_type="email_body",
            # Email-specific fields
            sender=senders[0] if senders else None,
            recipients=list(set(recipients)),
            subject_line=subjects[0] if subjects else None,
            parties_mentioned=list(set(senders + recipients)),
        )

