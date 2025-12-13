"""Image processor using GPT-4 Vision for description and analysis."""

import base64
import logging
from pathlib import Path
from typing import Optional

from ..config import settings
from ..models import (
    CaseId,
    DocumentMetadata,
    DocumentType,
    FileType,
    ProcessedDocument,
)

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Process images using GPT-4 Vision for detailed descriptions."""

    def __init__(
        self,
        model: str = "gpt-4o",
        max_tokens: int = 1000,
        detail: str = "high",  # "low", "high", or "auto"
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.detail = detail
        self._client = None

    def _get_client(self):
        """Get or create OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=settings.openai_api_key)
        return self._client

    def process(
        self,
        file_path: Path | str,
        case_id: CaseId,
        doc_type: DocumentType = DocumentType.PHOTOGRAPH,
        case_name: str = "",
        custom_prompt: Optional[str] = None,
        **metadata_overrides,
    ) -> ProcessedDocument:
        """
        Process an image using GPT-4 Vision.

        Args:
            file_path: Path to the image file
            case_id: Case identifier
            doc_type: Type of document (photograph, chart, etc.)
            case_name: Name of the case
            custom_prompt: Custom prompt for image analysis
            **metadata_overrides: Additional metadata fields

        Returns:
            ProcessedDocument with image description
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Image file not found: {file_path}")

        logger.info(f"Processing image: {file_path.name}")
        
        import time
        start_time = time.time()

        # Initialize metadata
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_type=FileType.IMAGE,
            case_id=case_id,
            case_name=case_name,
            doc_type=doc_type,
            **metadata_overrides,
        )

        # Determine prompt based on document type
        if custom_prompt:
            prompt = custom_prompt
        elif doc_type == DocumentType.CHART:
            prompt = self._get_chart_prompt()
        elif doc_type == DocumentType.PHOTOGRAPH:
            prompt = self._get_photo_prompt()
        else:
            prompt = self._get_general_prompt()

        # Analyze image with GPT-4 Vision
        description = self._analyze_image(file_path, prompt)

        processing_time = time.time() - start_time
        metadata.processed = True

        return ProcessedDocument(
            metadata=metadata,
            raw_text=description,
            extracted_images=[str(file_path.absolute())],
            processing_time_seconds=processing_time,
        )

    def _analyze_image(self, image_path: Path, prompt: str) -> str:
        """Send image to GPT-4 Vision for analysis."""
        try:
            client = self._get_client()
            
            # Encode image to base64
            base64_image = self._encode_image(image_path)
            
            # Determine media type
            suffix = image_path.suffix.lower()
            media_types = {
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".png": "image/png",
                ".gif": "image/gif",
                ".webp": "image/webp",
            }
            media_type = media_types.get(suffix, "image/jpeg")

            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt,
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{media_type};base64,{base64_image}",
                                    "detail": self.detail,
                                },
                            },
                        ],
                    }
                ],
                max_tokens=self.max_tokens,
            )

            description = response.choices[0].message.content
            logger.info(f"Image analysis complete for {image_path.name}")
            return description

        except Exception as e:
            logger.error(f"Image analysis failed: {e}")
            return f"[Image analysis failed: {e}]"

    def _encode_image(self, image_path: Path) -> str:
        """Encode image to base64."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _get_general_prompt(self) -> str:
        """General prompt for image analysis."""
        return """Analyze this image in detail for legal documentation purposes. Provide:

1. **Description**: A comprehensive description of what the image shows
2. **Key Elements**: List all significant objects, people, text, or elements visible
3. **Context**: Any contextual information that can be inferred
4. **Text/Labels**: Transcribe any visible text, signs, labels, or documents
5. **Relevant Details**: Any details that could be legally significant

Be thorough and objective. Describe only what is visible, not interpretations."""

    def _get_photo_prompt(self) -> str:
        """Prompt for photograph evidence analysis."""
        return """Analyze this photograph for legal evidence documentation. Provide:

1. **Scene Description**: Detailed description of the scene/setting
2. **Subjects**: People, objects, or elements that are the focus
3. **Environment**: Location indicators, lighting, time of day clues
4. **Condition**: State/condition of subjects (if applicable)
5. **Visible Text**: Any signs, documents, labels, or text visible
6. **Identifying Features**: Unique or distinguishing characteristics
7. **Potential Significance**: Elements that may have legal relevance

Be factual and objective. Document observable facts only."""

    def _get_chart_prompt(self) -> str:
        """Prompt for chart/graph analysis."""
        return """Analyze this chart/graph in detail. Extract and provide:

1. **Chart Type**: What type of visualization (bar, line, pie, table, etc.)
2. **Title/Labels**: Chart title, axis labels, legend items
3. **Data Points**: Key data values, numbers, percentages shown
4. **Trends**: Notable trends, patterns, or comparisons visible
5. **Time Period**: Any dates or time ranges indicated
6. **Source**: Data source if cited
7. **Key Findings**: Main conclusions that can be drawn from the data

Transcribe all numerical data accurately. Be precise with values."""

    def analyze_document_image(
        self,
        image_path: Path | str,
        extract_text: bool = True,
    ) -> dict:
        """
        Analyze an image of a document (e.g., scanned page).
        
        Returns dict with 'text' (OCR) and 'description' (analysis).
        """
        image_path = Path(image_path)
        
        prompt = """This is an image of a document. Please:

1. **Transcribe**: Extract ALL text visible in the document, preserving structure
2. **Document Type**: Identify what type of document this is
3. **Key Information**: Highlight important details (dates, names, amounts, etc.)
4. **Quality Notes**: Note any illegible sections or quality issues

Provide the full text transcription first, then your analysis."""

        description = self._analyze_image(image_path, prompt)
        
        return {
            "text": description,
            "description": description,
            "image_path": str(image_path),
        }

    def batch_process(
        self,
        image_paths: list[Path | str],
        case_id: CaseId,
        doc_type: DocumentType = DocumentType.PHOTOGRAPH,
        case_name: str = "",
    ) -> list[ProcessedDocument]:
        """Process multiple images."""
        results = []
        for path in image_paths:
            try:
                result = self.process(
                    file_path=path,
                    case_id=case_id,
                    doc_type=doc_type,
                    case_name=case_name,
                )
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {path}: {e}")
        return results

