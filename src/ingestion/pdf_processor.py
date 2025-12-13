"""PDF document processor using PyMuPDF and Unstructured."""

import base64
import io
import logging
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF
from PIL import Image

from ..config import settings
from ..models import (
    CaseId,
    DocumentMetadata,
    DocumentType,
    FileType,
    ProcessedDocument,
)

logger = logging.getLogger(__name__)


class PDFProcessor:
    """Process PDF documents extracting text, images, and metadata."""

    def __init__(
        self,
        extract_images: bool = True,
        min_image_size: int = 100,  # Minimum width/height in pixels
        image_output_format: str = "png",
    ):
        self.extract_images = extract_images
        self.min_image_size = min_image_size
        self.image_output_format = image_output_format

    def process(
        self,
        file_path: Path | str,
        case_id: CaseId,
        doc_type: DocumentType = DocumentType.OTHER,
        case_name: str = "",
        **metadata_overrides,
    ) -> ProcessedDocument:
        """
        Process a PDF file and extract its contents.

        Args:
            file_path: Path to the PDF file
            case_id: Case identifier
            doc_type: Type of legal document
            case_name: Name of the case
            **metadata_overrides: Additional metadata fields to override

        Returns:
            ProcessedDocument with extracted text, images, and metadata
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        logger.info(f"Processing PDF: {file_path.name}")
        
        import time
        start_time = time.time()

        # Initialize metadata
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_type=FileType.PDF,
            case_id=case_id,
            case_name=case_name,
            doc_type=doc_type,
            **metadata_overrides,
        )

        # Open PDF with PyMuPDF
        doc = fitz.open(file_path)
        metadata.page_count = len(doc)

        # Extract text from all pages
        full_text = []
        page_texts = []
        extracted_images = []
        tables = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract text
            text = page.get_text("text")
            page_texts.append({
                "page_number": page_num + 1,
                "text": text,
            })
            full_text.append(f"[Page {page_num + 1}]\n{text}")

            # Extract images if enabled
            if self.extract_images:
                page_images = self._extract_images_from_page(
                    page, page_num + 1, file_path
                )
                extracted_images.extend(page_images)

            # Try to extract tables
            page_tables = self._extract_tables_from_page(page, page_num + 1)
            tables.extend(page_tables)

        doc.close()

        # Calculate processing time
        processing_time = time.time() - start_time

        # Mark as processed
        metadata.processed = True

        return ProcessedDocument(
            metadata=metadata,
            raw_text="\n\n".join(full_text),
            extracted_images=extracted_images,
            tables=tables,
            processing_time_seconds=processing_time,
        )

    def _extract_images_from_page(
        self,
        page: fitz.Page,
        page_number: int,
        source_file: Path,
    ) -> list[str]:
        """Extract images from a PDF page."""
        extracted = []
        image_list = page.get_images()

        for img_index, img in enumerate(image_list):
            try:
                xref = img[0]
                base_image = page.parent.extract_image(xref)
                
                if base_image:
                    image_bytes = base_image["image"]
                    image = Image.open(io.BytesIO(image_bytes))
                    
                    # Skip small images (likely icons or artifacts)
                    if (image.width < self.min_image_size or 
                        image.height < self.min_image_size):
                        continue

                    # Save image to processed directory
                    output_dir = settings.processed_data_dir / "images"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    
                    image_filename = (
                        f"{source_file.stem}_p{page_number}_img{img_index + 1}"
                        f".{self.image_output_format}"
                    )
                    output_path = output_dir / image_filename
                    
                    # Convert to RGB if necessary and save
                    if image.mode in ('RGBA', 'P'):
                        image = image.convert('RGB')
                    image.save(output_path, self.image_output_format.upper())
                    
                    extracted.append(str(output_path))
                    logger.debug(f"Extracted image: {output_path}")

            except Exception as e:
                logger.warning(f"Failed to extract image {img_index} from page {page_number}: {e}")

        return extracted

    def _extract_tables_from_page(
        self,
        page: fitz.Page,
        page_number: int,
    ) -> list[dict]:
        """Extract tables from a PDF page using PyMuPDF's table detection."""
        tables = []
        
        try:
            # PyMuPDF 1.23+ has built-in table detection
            found_tables = page.find_tables()
            
            for table_idx, table in enumerate(found_tables):
                table_data = table.extract()
                if table_data and len(table_data) > 1:  # At least header + 1 row
                    tables.append({
                        "page_number": page_number,
                        "table_index": table_idx,
                        "data": table_data,
                        "row_count": len(table_data),
                        "col_count": len(table_data[0]) if table_data else 0,
                    })
        except AttributeError:
            # Older PyMuPDF version without find_tables
            logger.debug("Table extraction not available in this PyMuPDF version")
        except Exception as e:
            logger.warning(f"Table extraction failed on page {page_number}: {e}")

        return tables

    def extract_text_by_page(self, file_path: Path | str) -> list[dict]:
        """
        Extract text from each page separately.
        
        Returns:
            List of dicts with page_number and text for each page
        """
        file_path = Path(file_path)
        doc = fitz.open(file_path)
        
        pages = []
        for page_num in range(len(doc)):
            page = doc[page_num]
            pages.append({
                "page_number": page_num + 1,
                "text": page.get_text("text"),
            })
        
        doc.close()
        return pages

    def get_page_count(self, file_path: Path | str) -> int:
        """Get the number of pages in a PDF."""
        file_path = Path(file_path)
        doc = fitz.open(file_path)
        count = len(doc)
        doc.close()
        return count

    def image_to_base64(self, image_path: Path | str) -> str:
        """Convert an image to base64 for API calls."""
        image_path = Path(image_path)
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

