"""Unified ingestion pipeline for processing all document types."""

import logging
from pathlib import Path
from typing import Optional

from ..config import SUPPORTED_EXTENSIONS, settings
from ..models import (
    CaseId,
    DocumentMetadata,
    DocumentType,
    FileType,
    ProcessedDocument,
)
from .audio_processor import AudioProcessor
from .image_processor import ImageProcessor
from .pdf_processor import PDFProcessor
from .video_processor import VideoProcessor

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Unified pipeline for processing documents of any supported type.
    
    Automatically routes files to the appropriate processor based on extension.
    """

    def __init__(
        self,
        whisper_model: str = "base",
        vision_model: str = "gpt-4o",
        extract_images: bool = True,
        extract_keyframes: bool = True,
        keyframe_interval: int = 30,
    ):
        """
        Initialize the ingestion pipeline.

        Args:
            whisper_model: Whisper model for audio transcription
            vision_model: OpenAI model for image analysis
            extract_images: Whether to extract images from PDFs
            extract_keyframes: Whether to extract keyframes from videos
            keyframe_interval: Seconds between keyframe extractions
        """
        self.pdf_processor = PDFProcessor(extract_images=extract_images)
        self.video_processor = VideoProcessor(
            extract_keyframes=extract_keyframes,
            keyframe_interval=keyframe_interval,
            whisper_model=whisper_model,
        )
        self.audio_processor = AudioProcessor(whisper_model=whisper_model)
        self.image_processor = ImageProcessor(model=vision_model)

        # Build extension to file type mapping
        self._ext_to_type = {}
        for file_type, extensions in SUPPORTED_EXTENSIONS.items():
            for ext in extensions:
                self._ext_to_type[ext] = file_type

    def process(
        self,
        file_path: Path | str,
        case_id: CaseId,
        doc_type: Optional[DocumentType] = None,
        case_name: str = "",
        **metadata_overrides,
    ) -> ProcessedDocument:
        """
        Process a document of any supported type.

        Args:
            file_path: Path to the document
            case_id: Case identifier
            doc_type: Document type (auto-detected if not provided)
            case_name: Name of the case
            **metadata_overrides: Additional metadata to set

        Returns:
            ProcessedDocument with extracted content
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        # Determine file type from extension
        suffix = file_path.suffix.lower()
        file_type = self._ext_to_type.get(suffix)
        
        if file_type is None:
            raise ValueError(f"Unsupported file type: {suffix}")

        # Auto-detect document type if not provided
        if doc_type is None:
            doc_type = self._infer_doc_type(file_type, file_path)

        logger.info(f"Processing {file_type} file: {file_path.name}")

        # Route to appropriate processor
        if file_type == "pdf":
            return self.pdf_processor.process(
                file_path=file_path,
                case_id=case_id,
                doc_type=doc_type,
                case_name=case_name,
                **metadata_overrides,
            )
        elif file_type == "video":
            return self.video_processor.process(
                file_path=file_path,
                case_id=case_id,
                doc_type=doc_type,
                case_name=case_name,
                **metadata_overrides,
            )
        elif file_type == "audio":
            return self.audio_processor.process(
                file_path=file_path,
                case_id=case_id,
                doc_type=doc_type,
                case_name=case_name,
                **metadata_overrides,
            )
        elif file_type == "image":
            return self.image_processor.process(
                file_path=file_path,
                case_id=case_id,
                doc_type=doc_type,
                case_name=case_name,
                **metadata_overrides,
            )
        elif file_type == "document":
            return self._process_document(
                file_path=file_path,
                case_id=case_id,
                doc_type=doc_type,
                case_name=case_name,
                **metadata_overrides,
            )
        else:
            raise ValueError(f"No processor for file type: {file_type}")

    def _infer_doc_type(self, file_type: str, file_path: Path) -> DocumentType:
        """Infer document type from file type and name."""
        name_lower = file_path.stem.lower()

        # Check filename for clues - order matters for specificity
        # More specific patterns first, then general ones
        type_hints = [
            # Cross-complaint and amended complaints all map to COMPLAINT
            ("cross-complaint", DocumentType.COMPLAINT),
            ("crosscomplaint", DocumentType.COMPLAINT),
            ("cross complaint", DocumentType.COMPLAINT),
            ("amended complaint", DocumentType.COMPLAINT),
            ("first amended", DocumentType.COMPLAINT),
            ("second amended", DocumentType.COMPLAINT),
            ("complaint", DocumentType.COMPLAINT),
            # Declarations
            ("declaration", DocumentType.DECLARATION),
            ("decl", DocumentType.DECLARATION),
            # Motions (including opposition)
            ("opposition", DocumentType.MOTION),
            ("opp to", DocumentType.MOTION),
            ("motion", DocumentType.MOTION),
            # Depositions
            ("deposition", DocumentType.DEPOSITION),
            ("depo", DocumentType.DEPOSITION),
            # Exhibits
            ("exhibit", DocumentType.EXHIBIT),
            ("exh", DocumentType.EXHIBIT),
            # Evidence
            ("evidence", DocumentType.EVIDENCE),
            # Transcripts
            ("transcript", DocumentType.TRANSCRIPT),
            # Rulings and orders
            ("ruling", DocumentType.RULING),
            ("order", DocumentType.RULING),
            ("judgment", DocumentType.RULING),
            # Grant agreement (specific, before general)
            ("grant agreement", DocumentType.GRANT_AGREEMENT),
            ("grant_agreement", DocumentType.GRANT_AGREEMENT),
            # Contracts and agreements
            ("contract", DocumentType.CONTRACT),
            ("agreement", DocumentType.AGREEMENT),
            # Annual report (specific)
            ("annual report", DocumentType.ANNUAL_REPORT),
            ("annual_report", DocumentType.ANNUAL_REPORT),
            # Budget report (specific)
            ("budget report", DocumentType.BUDGET_REPORT),
            ("financial status report", DocumentType.BUDGET_REPORT),
            # General reports
            ("narrative report", DocumentType.REPORT),
            ("narrative_report", DocumentType.REPORT),
            ("budget", DocumentType.REPORT),
            ("report", DocumentType.REPORT),
            # Correspondence
            ("letter", DocumentType.LETTER),
            ("mail", DocumentType.EMAIL),
            ("email", DocumentType.EMAIL),
            ("correspondence", DocumentType.LETTER),
            # Briefs
            ("brief", DocumentType.BRIEF),
            ("memorandum", DocumentType.MEMO),
            ("memo", DocumentType.MEMO),
            ("reply", DocumentType.BRIEF),
            # Discovery
            ("interrogator", DocumentType.SUBPOENA),
            ("request for production", DocumentType.SUBPOENA),
            ("subpoena", DocumentType.SUBPOENA),
            # Notices
            ("notice", DocumentType.NOTICE),
            # Affidavits
            ("affidavit", DocumentType.AFFIDAVIT),
            # Cannabis/social equity specific
            ("license", DocumentType.LICENSE),
            ("permit", DocumentType.PERMIT),
            ("invoice", DocumentType.INVOICE),
            ("receipt", DocumentType.RECEIPT),
            # Newsletter/bulletin
            ("newsletter", DocumentType.NEWSLETTER),
            ("bulletin", DocumentType.BULLETIN),
            ("news bulletin", DocumentType.NEWSLETTER),
        ]

        for hint, dtype in type_hints:
            if hint in name_lower:
                return dtype

        # Default based on file type
        defaults = {
            "pdf": DocumentType.OTHER,
            "video": DocumentType.VIDEO_EVIDENCE,
            "audio": DocumentType.AUDIO_EVIDENCE,
            "image": DocumentType.PHOTOGRAPH,
            "document": DocumentType.OTHER,
        }
        
        return defaults.get(file_type, DocumentType.OTHER)

    def _process_document(
        self,
        file_path: Path,
        case_id: CaseId,
        doc_type: DocumentType,
        case_name: str,
        **metadata_overrides,
    ) -> ProcessedDocument:
        """Process document files (.docx, .txt, etc.)."""
        import time
        start_time = time.time()

        suffix = file_path.suffix.lower()
        
        if suffix == ".txt":
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        elif suffix in [".docx", ".doc"]:
            text = self._extract_docx_text(file_path)
        else:
            text = f"[Unsupported document format: {suffix}]"

        metadata = DocumentMetadata(
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_type=FileType.DOCUMENT,
            case_id=case_id,
            case_name=case_name,
            doc_type=doc_type,
            processed=True,
            **metadata_overrides,
        )

        return ProcessedDocument(
            metadata=metadata,
            raw_text=text,
            processing_time_seconds=time.time() - start_time,
        )

    def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from a DOCX file."""
        try:
            from docx import Document
            doc = Document(str(file_path))
            paragraphs = [p.text for p in doc.paragraphs]
            return "\n\n".join(paragraphs)
        except ImportError:
            logger.warning("python-docx not installed. Install with: pip install python-docx")
            return "[DOCX extraction requires python-docx]"
        except Exception as e:
            logger.error(f"DOCX extraction failed: {e}")
            return f"[DOCX extraction failed: {e}]"

    def process_directory(
        self,
        directory: Path | str,
        case_id: CaseId,
        case_name: str = "",
        recursive: bool = True,
        skip_errors: bool = True,
    ) -> list[ProcessedDocument]:
        """
        Process all supported documents in a directory.

        Args:
            directory: Directory path
            case_id: Case identifier for all documents
            case_name: Name of the case
            recursive: Whether to process subdirectories
            skip_errors: Whether to skip files that fail processing

        Returns:
            List of processed documents
        """
        directory = Path(directory)
        
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")

        # Collect all supported files
        all_extensions = list(self._ext_to_type.keys())
        files = []
        
        if recursive:
            for ext in all_extensions:
                files.extend(directory.rglob(f"*{ext}"))
        else:
            for ext in all_extensions:
                files.extend(directory.glob(f"*{ext}"))

        logger.info(f"Found {len(files)} supported files in {directory}")

        # Process each file
        results = []
        for file_path in files:
            try:
                result = self.process(
                    file_path=file_path,
                    case_id=case_id,
                    case_name=case_name,
                )
                results.append(result)
                logger.info(f"Processed: {file_path.name}")
            except Exception as e:
                if skip_errors:
                    logger.error(f"Failed to process {file_path.name}: {e}")
                else:
                    raise

        logger.info(f"Successfully processed {len(results)}/{len(files)} files")
        return results

    def get_supported_extensions(self) -> list[str]:
        """Get list of all supported file extensions."""
        return list(self._ext_to_type.keys())

    def is_supported(self, file_path: Path | str) -> bool:
        """Check if a file type is supported."""
        file_path = Path(file_path)
        return file_path.suffix.lower() in self._ext_to_type

