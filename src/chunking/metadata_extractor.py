"""Extract metadata from document content."""

import logging
import re
from datetime import date, datetime
from typing import Optional

from ..models import DocumentType, ProcessedDocument

logger = logging.getLogger(__name__)


class MetadataExtractor:
    """
    Extract metadata from document content.
    
    Extracts:
    - Dates
    - Party names
    - Exhibit numbers
    - Bates numbers
    - Document type hints
    """

    # Date patterns
    DATE_PATTERNS = [
        # MM/DD/YYYY or MM-DD-YYYY
        (r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b', '%m/%d/%Y'),
        # Month DD, YYYY
        (r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b', 'month_name'),
        # DD Month YYYY
        (r'\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b', 'day_month'),
        # YYYY-MM-DD (ISO format)
        (r'\b(\d{4})-(\d{2})-(\d{2})\b', '%Y-%m-%d'),
    ]

    MONTH_MAP = {
        'january': 1, 'february': 2, 'march': 3, 'april': 4,
        'may': 5, 'june': 6, 'july': 7, 'august': 8,
        'september': 9, 'october': 10, 'november': 11, 'december': 12,
    }

    # Document type indicators - organized by specificity (most specific first)
    # Use list of tuples for ordered matching
    DOC_TYPE_INDICATORS_ORDERED = [
        # Complaint (includes cross-complaint and amended - all map to COMPLAINT)
        (DocumentType.COMPLAINT, [
            r'\bCROSS[-\s]?COMPLAINT\b',
            r'\bFIRST\s+AMENDED\s+COMPLAINT\b',
            r'\bSECOND\s+AMENDED\s+COMPLAINT\b',
            r'\bAMENDED\s+COMPLAINT\b',
            r'\bCOMPLAINT\s+FOR\b',
            r'\bPLAINTIFF.{0,20}COMPLAINS\b',
            r'\bCOMPLAINT\b',
        ]),
        # Declaration
        (DocumentType.DECLARATION, [
            r'\bDECLARATION\s+OF\b',
            r'\bDECLARATION\s+IN\s+SUPPORT\b',
            r'\bI,\s+[A-Z][a-z]+.{0,50}declare\b',
            r'\bI\s+DECLARE\s+UNDER\s+PENALTY\s+OF\s+PERJURY\b',
            r'\bDECLARE\s+AS\s+FOLLOWS\b',
        ]),
        # Motion (includes opposition, reply briefs since they're motion-related)
        (DocumentType.MOTION, [
            r'\bMOTION\s+(TO|FOR)\b',
            r'\bNOTICE\s+OF\s+MOTION\b',
            r'\bMEMORANDUM\s+IN\s+SUPPORT\b',
            r'\bMOTION\s+AND\s+MEMORANDUM\b',
            r'\bOPPOSITION\s+TO\s+MOTION\b',
            r'\bOPPOSITION\s+TO\s+DEFENDANT',
            r'\bOPPOSITION\s+TO\s+PLAINTIFF',
        ]),
        # Brief (standalone briefs)
        (DocumentType.BRIEF, [
            r'\bOPPOSITION\s+BRIEF\b',
            r'\bREPLY\s+BRIEF\b',
            r'\bOPENING\s+BRIEF\b',
            r'\bMEMORANDUM\s+OF\s+POINTS\s+AND\s+AUTHORITIES\b',
            r'\bPOINTS\s+AND\s+AUTHORITIES\b',
        ]),
        # Deposition
        (DocumentType.DEPOSITION, [
            r'\bDEPOSITION\s+OF\b',
            r'\bORAL\s+EXAMINATION\b',
            r'\bWITNESS.{0,20}SWORN\b',
            r'\bDEPONENT\b',
        ]),
        # Ruling/Order
        (DocumentType.RULING, [
            r'\bORDER\s+(GRANTING|DENYING|RE:)\b',
            r'\bJUDGMENT\b',
            r'\bRULING\s+ON\b',
            r'\bMINUTE\s+ORDER\b',
            r'\bTENTATIVE\s+RULING\b',
        ]),
        # Grant Agreement (specific, before general contract)
        (DocumentType.GRANT_AGREEMENT, [
            r'\bGRANT\s+AGREEMENT\b',
        ]),
        # Annual Report (specific, before general report)
        (DocumentType.ANNUAL_REPORT, [
            r'\bANNUAL\s+REPORT\b',
        ]),
        # Budget Report (specific)
        (DocumentType.BUDGET_REPORT, [
            r'\bBUDGET\s+REPORT\b',
            r'\bFINANCIAL\s+STATUS\s+REPORT\b',
            r'\bMID-YEAR\s+FINANCIAL\b',
        ]),
        # Report (general)
        (DocumentType.REPORT, [
            r'\bNARRATIVE\s+REPORT\b',
            r'\bPROGRESS\s+REPORT\b',
            r'\bFINANCIAL\s+REPORT\b',
            r'\bSTATUS\s+REPORT\b',
        ]),
        # Contract/Agreement
        (DocumentType.CONTRACT, [
            r'\bSERVICE\s+AGREEMENT\b',
            r'\bCONTRACT\s+(FOR|BETWEEN)\b',
            r'\bTERMS\s+AND\s+CONDITIONS\b',
            r'\bMEMORANDUM\s+OF\s+UNDERSTANDING\b',
        ]),
        # Lease
        (DocumentType.LEASE, [
            r'\bLEASE\s+AGREEMENT\b',
            r'\bRENTAL\s+AGREEMENT\b',
        ]),
        # Notice
        (DocumentType.NOTICE, [
            r'\bNOTICE\s+OF\s+HEARING\b',
            r'\bNOTICE\s+TO\b',
            r'\bNOTICE\s+OF\s+ENTRY\b',
        ]),
        # Subpoena
        (DocumentType.SUBPOENA, [
            r'\bSUBPOENA\b',
            r'\bINTERROGATOR(Y|IES)\b',
            r'\bREQUEST\s+FOR\s+PRODUCTION\b',
            r'\bREQUEST\s+FOR\s+ADMISSION\b',
        ]),
        # Affidavit
        (DocumentType.AFFIDAVIT, [
            r'\bAFFIDAVIT\s+OF\b',
            r'\bSWORN\s+STATEMENT\b',
        ]),
        # Email
        (DocumentType.EMAIL, [
            r'\bFrom:.*@.*\bTo:\b',
            r'\bCity\s+of\s+Los\s+Angeles\s+Mail\b',
        ]),
        # Letter (more general, should be near end)
        (DocumentType.LETTER, [
            r'\bDear\s+[A-Z][a-z]+',
            r'\bSincerely,\b',
            r'\bRe:\s+',
            r'\bVia\s+(Email|Certified\s+Mail|Fax)\b',
        ]),
        # Newsletter/Bulletin
        (DocumentType.NEWSLETTER, [
            r'\bNEWS\s+BULLETIN\b',
            r'\bNEWSLETTER\b',
        ]),
        # License
        (DocumentType.LICENSE, [
            r'\bLICENSE\s+APPLICATION\b',
            r'\bBUSINESS\s+LICENSE\b',
            r'\bCANNABIS\s+LICENSE\b',
        ]),
        # Permit
        (DocumentType.PERMIT, [
            r'\bPERMIT\s+APPLICATION\b',
            r'\bCONDITIONAL\s+USE\s+PERMIT\b',
        ]),
    ]

    # Keep the dict format for backwards compatibility
    DOC_TYPE_INDICATORS = {
        doc_type: patterns for doc_type, patterns in DOC_TYPE_INDICATORS_ORDERED
    }

    # Exhibit pattern
    EXHIBIT_PATTERNS = [
        r'Exhibit\s+([A-Z0-9]+(?:-\d+)?)',
        r'Exh\.\s*([A-Z0-9]+)',
        r'Ex\.\s*([A-Z0-9]+)',
    ]

    # Bates number patterns
    BATES_PATTERNS = [
        r'([A-Z]{2,}[-_]?\d{4,})',  # ABC001234 or ABC-001234
        r'BATES\s*(?:NO\.?|#)?\s*(\d+)',
    ]

    def extract_all(self, document: ProcessedDocument) -> ProcessedDocument:
        """
        Extract all metadata from document and update it.
        
        Args:
            document: ProcessedDocument to enrich
            
        Returns:
            Updated ProcessedDocument
        """
        text = document.raw_text
        metadata = document.metadata

        # Extract date if not set
        if metadata.document_date is None:
            metadata.document_date = self.extract_date(text)

        # Extract exhibit number if not set
        if metadata.exhibit_number is None:
            metadata.exhibit_number = self.extract_exhibit_number(text)

        # Extract Bates number if not set
        if metadata.bates_number is None:
            metadata.bates_number = self.extract_bates_number(text)

        # Extract parties
        if not metadata.parties_mentioned:
            metadata.parties_mentioned = self.extract_parties(text)

        # Always run content-based document type detection
        # Content detection is more accurate than filename for legal documents
        # because it looks at actual document headers (e.g., "DECLARATION OF", "MOTION TO")
        content_type = self.infer_document_type(text)

        if content_type:
            # Content detection found a match - use it (overrides filename detection)
            metadata.doc_type = content_type
        # If content detection returns None, keep the filename-based type (or OTHER)

        return document

    def extract_date(self, text: str) -> Optional[date]:
        """Extract the most prominent date from text."""
        dates_found = []

        # Look for dates in first portion of document (usually header)
        header_text = text[:2000]

        for pattern, format_hint in self.DATE_PATTERNS:
            matches = re.finditer(pattern, header_text, re.IGNORECASE)
            
            for match in matches:
                try:
                    if format_hint == 'month_name':
                        month = self.MONTH_MAP[match.group(1).lower()]
                        day = int(match.group(2))
                        year = int(match.group(3))
                        dates_found.append(date(year, month, day))
                    elif format_hint == 'day_month':
                        day = int(match.group(1))
                        month = self.MONTH_MAP[match.group(2).lower()]
                        year = int(match.group(3))
                        dates_found.append(date(year, month, day))
                    elif format_hint == '%m/%d/%Y':
                        month = int(match.group(1))
                        day = int(match.group(2))
                        year = int(match.group(3))
                        dates_found.append(date(year, month, day))
                    elif format_hint == '%Y-%m-%d':
                        year = int(match.group(1))
                        month = int(match.group(2))
                        day = int(match.group(3))
                        dates_found.append(date(year, month, day))
                except (ValueError, KeyError):
                    continue

        if dates_found:
            # Return the most recent reasonable date
            now = date.today()
            valid_dates = [d for d in dates_found if d <= now and d.year >= 1990]
            if valid_dates:
                return max(valid_dates)

        return None

    def extract_exhibit_number(self, text: str) -> Optional[str]:
        """Extract exhibit number from document."""
        # Check header area first
        header_text = text[:1000]

        for pattern in self.EXHIBIT_PATTERNS:
            match = re.search(pattern, header_text, re.IGNORECASE)
            if match:
                return f"Exhibit {match.group(1)}"

        # Check full text
        for pattern in self.EXHIBIT_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return f"Exhibit {match.group(1)}"

        return None

    def extract_bates_number(self, text: str) -> Optional[str]:
        """Extract Bates stamp number from document."""
        for pattern in self.BATES_PATTERNS:
            match = re.search(pattern, text)
            if match:
                return match.group(1)
        return None

    def extract_parties(self, text: str, max_parties: int = 10) -> list[str]:
        """
        Extract party names from document.
        
        Uses simple heuristics; for better results, use NER.
        """
        parties = set()

        # Look for "v." pattern (case names)
        case_pattern = r'([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\s+v\.\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)'
        for match in re.finditer(case_pattern, text[:3000]):
            parties.add(match.group(1))
            parties.add(match.group(2))

        # Look for PLAINTIFF/DEFENDANT labels
        party_label_pattern = r'(PLAINTIFF|DEFENDANT|PETITIONER|RESPONDENT)[S]?[:\s]+([A-Z][A-Za-z\s,]+?)(?:\n|,\s*(?:a|an|the)|\.)'
        for match in re.finditer(party_label_pattern, text[:3000], re.IGNORECASE):
            name = match.group(2).strip()
            if name and len(name) < 100:
                parties.add(name)

        # Filter out common non-party terms
        exclude_terms = {
            'The Court', 'United States', 'State of California',
            'Your Honor', 'The Defendant', 'The Plaintiff',
            'Superior Court', 'District Court', 'County of',
        }

        parties = {p for p in parties if p not in exclude_terms and len(p) > 2}

        return list(parties)[:max_parties]

    def infer_document_type(self, text: str) -> Optional[DocumentType]:
        """
        Infer document type from content patterns.

        Uses ordered matching to ensure specificity (e.g., cross-complaint
        matches before complaint).

        Returns None if unable to determine.
        """
        # Check header area (first ~2000 chars where type indicators usually appear)
        header_text = text[:2000].upper()

        # Use ordered list for proper precedence
        for doc_type, patterns in self.DOC_TYPE_INDICATORS_ORDERED:
            for pattern in patterns:
                if re.search(pattern, header_text, re.IGNORECASE):
                    return doc_type

        return None

    def extract_case_number(self, text: str) -> Optional[str]:
        """Extract case number from document."""
        patterns = [
            r'Case\s*(?:No\.?|Number|#)\s*[:\s]*([A-Z0-9]+-[A-Z0-9-]+)',
            r'No\.\s*([A-Z0-9]+-[A-Z0-9-]+)',
            r'Docket\s*(?:No\.?|#)\s*[:\s]*([A-Z0-9-]+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text[:2000], re.IGNORECASE)
            if match:
                return match.group(1)

        return None

    def extract_court(self, text: str) -> Optional[str]:
        """Extract court name from document."""
        patterns = [
            r'(SUPERIOR COURT OF [A-Z\s]+)',
            r'(UNITED STATES DISTRICT COURT[A-Z\s,]+)',
            r'(COURT OF APPEAL[S]?[A-Z\s,]+)',
            r'IN THE ([A-Z\s]+ COURT)',
        ]

        for pattern in patterns:
            match = re.search(pattern, text[:1500])
            if match:
                return match.group(1).strip()

        return None

