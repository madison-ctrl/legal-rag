"""Audio processor for transcription using Whisper."""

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


class AudioProcessor:
    """Process audio files and generate transcripts using Whisper."""

    def __init__(
        self,
        whisper_model: str = "base",
        language: str = "en",
    ):
        self.whisper_model = whisper_model
        self.language = language
        self._whisper_loaded = False
        self._whisper = None

    def _load_whisper(self):
        """Lazy load Whisper model."""
        if not self._whisper_loaded:
            try:
                import whisper
                logger.info(f"Loading Whisper model: {self.whisper_model}")
                self._whisper = whisper.load_model(self.whisper_model)
                self._whisper_loaded = True
            except ImportError:
                logger.warning(
                    "Whisper not installed. Install with: pip install openai-whisper"
                )
                self._whisper = None
                self._whisper_loaded = True

    def process(
        self,
        file_path: Path | str,
        case_id: CaseId,
        doc_type: DocumentType = DocumentType.AUDIO_EVIDENCE,
        case_name: str = "",
        **metadata_overrides,
    ) -> ProcessedDocument:
        """
        Process an audio file and generate transcript.

        Args:
            file_path: Path to the audio file
            case_id: Case identifier
            doc_type: Type of legal document
            case_name: Name of the case
            **metadata_overrides: Additional metadata fields

        Returns:
            ProcessedDocument with transcript
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Audio file not found: {file_path}")

        logger.info(f"Processing audio: {file_path.name}")
        
        import time
        start_time = time.time()

        # Get audio duration
        duration = self._get_duration(file_path)

        # Initialize metadata
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_type=FileType.AUDIO,
            case_id=case_id,
            case_name=case_name,
            doc_type=doc_type,
            duration_seconds=duration,
            **metadata_overrides,
        )

        # Transcribe
        transcript, segments = self._transcribe(file_path)

        # Format with timestamps
        if segments:
            full_text = self._format_transcript_with_timestamps(segments)
        else:
            full_text = transcript

        processing_time = time.time() - start_time
        metadata.processed = True

        return ProcessedDocument(
            metadata=metadata,
            raw_text=full_text,
            processing_time_seconds=processing_time,
        )

    def _get_duration(self, file_path: Path) -> Optional[float]:
        """Get audio duration using pydub or ffprobe."""
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(str(file_path))
            return len(audio) / 1000.0  # Convert ms to seconds
        except Exception:
            pass

        # Fallback to ffprobe
        try:
            import json
            import subprocess
            
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v", "quiet",
                    "-print_format", "json",
                    "-show_format",
                    str(file_path),
                ],
                capture_output=True,
                text=True,
            )
            
            if result.returncode == 0:
                data = json.loads(result.stdout)
                return float(data.get("format", {}).get("duration", 0))
        except Exception as e:
            logger.warning(f"Failed to get audio duration: {e}")

        return None

    def _transcribe(self, audio_path: Path) -> tuple[str, list[dict]]:
        """Transcribe audio using Whisper."""
        self._load_whisper()
        
        if self._whisper is None:
            logger.error("Whisper model not available")
            return "", []

        try:
            logger.info(f"Transcribing: {audio_path.name}")
            result = self._whisper.transcribe(
                str(audio_path),
                language=self.language,
                task="transcribe",
                verbose=False,
            )
            
            transcript = result.get("text", "").strip()
            segments = result.get("segments", [])
            
            # Format segments
            formatted_segments = [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip(),
                }
                for seg in segments
            ]
            
            logger.info(f"Transcription complete: {len(formatted_segments)} segments")
            return transcript, formatted_segments
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return "", []

    def _format_transcript_with_timestamps(self, segments: list[dict]) -> str:
        """Format transcript with timestamps for each segment."""
        lines = []
        for seg in segments:
            start = self._format_time(seg["start"])
            end = self._format_time(seg["end"])
            text = seg["text"]
            lines.append(f"[{start} - {end}] {text}")
        return "\n".join(lines)

    @staticmethod
    def _format_time(seconds: float) -> str:
        """Format seconds as MM:SS or HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

    def transcribe_with_speaker_diarization(
        self,
        file_path: Path | str,
    ) -> list[dict]:
        """
        Transcribe with speaker diarization (who said what).
        
        Note: This requires additional setup with pyannote.audio.
        Returns segments with speaker labels.
        """
        # This is a placeholder for speaker diarization
        # Full implementation would require pyannote.audio
        logger.warning(
            "Speaker diarization not implemented. "
            "Requires pyannote.audio setup with HuggingFace token."
        )
        
        file_path = Path(file_path)
        _, segments = self._transcribe(file_path)
        
        # Return segments without speaker labels
        return segments

