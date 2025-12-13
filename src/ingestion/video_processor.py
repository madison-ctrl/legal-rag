"""Video processor for extracting audio transcripts and keyframes."""

import json
import logging
import subprocess
import tempfile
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


class VideoProcessor:
    """Process video files extracting transcripts and keyframes."""

    def __init__(
        self,
        extract_keyframes: bool = True,
        keyframe_interval: int = 30,  # Extract frame every N seconds
        whisper_model: str = "base",  # Use smaller model for speed, or "large-v3" for accuracy
    ):
        self.extract_keyframes = extract_keyframes
        self.keyframe_interval = keyframe_interval
        self.whisper_model = whisper_model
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
                logger.warning("Whisper not installed. Audio transcription disabled.")
                self._whisper = None
                self._whisper_loaded = True

    def process(
        self,
        file_path: Path | str,
        case_id: CaseId,
        doc_type: DocumentType = DocumentType.VIDEO_EVIDENCE,
        case_name: str = "",
        **metadata_overrides,
    ) -> ProcessedDocument:
        """
        Process a video file and extract transcript and keyframes.

        Args:
            file_path: Path to the video file
            case_id: Case identifier
            doc_type: Type of legal document
            case_name: Name of the case
            **metadata_overrides: Additional metadata fields

        Returns:
            ProcessedDocument with transcript and keyframe paths
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Video file not found: {file_path}")

        logger.info(f"Processing video: {file_path.name}")
        
        import time
        start_time = time.time()

        # Get video metadata
        duration = self._get_duration(file_path)

        # Initialize metadata
        metadata = DocumentMetadata(
            filename=file_path.name,
            file_path=str(file_path.absolute()),
            file_type=FileType.VIDEO,
            case_id=case_id,
            case_name=case_name,
            doc_type=doc_type,
            duration_seconds=duration,
            **metadata_overrides,
        )

        # Extract audio and transcribe
        transcript = ""
        transcript_segments = []
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio_file:
            audio_path = Path(audio_file.name)
            
            if self._extract_audio(file_path, audio_path):
                transcript, transcript_segments = self._transcribe_audio(audio_path)
                audio_path.unlink()  # Clean up temp file

        # Extract keyframes
        extracted_images = []
        if self.extract_keyframes:
            extracted_images = self._extract_keyframes(file_path)

        # Build full text with timestamps
        if transcript_segments:
            full_text = self._format_transcript_with_timestamps(transcript_segments)
        else:
            full_text = transcript

        processing_time = time.time() - start_time
        metadata.processed = True

        return ProcessedDocument(
            metadata=metadata,
            raw_text=full_text,
            extracted_images=extracted_images,
            processing_time_seconds=processing_time,
        )

    def _get_duration(self, file_path: Path) -> Optional[float]:
        """Get video duration using ffprobe."""
        try:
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
            logger.warning(f"Failed to get video duration: {e}")
        
        return None

    def _extract_audio(self, video_path: Path, audio_path: Path) -> bool:
        """Extract audio track from video using ffmpeg."""
        try:
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-i", str(video_path),
                    "-vn",  # No video
                    "-acodec", "pcm_s16le",  # PCM format for Whisper
                    "-ar", "16000",  # 16kHz sample rate
                    "-ac", "1",  # Mono
                    "-y",  # Overwrite
                    str(audio_path),
                ],
                capture_output=True,
                text=True,
            )
            
            if result.returncode != 0:
                logger.error(f"FFmpeg audio extraction failed: {result.stderr}")
                return False
            
            return True
            
        except FileNotFoundError:
            logger.error("FFmpeg not found. Please install FFmpeg.")
            return False
        except Exception as e:
            logger.error(f"Audio extraction failed: {e}")
            return False

    def _transcribe_audio(self, audio_path: Path) -> tuple[str, list[dict]]:
        """Transcribe audio using Whisper."""
        self._load_whisper()
        
        if self._whisper is None:
            return "", []

        try:
            logger.info(f"Transcribing audio: {audio_path}")
            result = self._whisper.transcribe(
                str(audio_path),
                language="en",
                task="transcribe",
            )
            
            transcript = result.get("text", "")
            segments = result.get("segments", [])
            
            # Format segments with timestamps
            formatted_segments = [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": seg["text"].strip(),
                }
                for seg in segments
            ]
            
            return transcript, formatted_segments
            
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return "", []

    def _extract_keyframes(self, video_path: Path) -> list[str]:
        """Extract keyframes from video at regular intervals."""
        extracted = []
        
        output_dir = settings.processed_data_dir / "keyframes"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Extract frames at interval
            output_pattern = output_dir / f"{video_path.stem}_frame_%04d.jpg"
            
            result = subprocess.run(
                [
                    "ffmpeg",
                    "-i", str(video_path),
                    "-vf", f"fps=1/{self.keyframe_interval}",  # 1 frame per N seconds
                    "-q:v", "2",  # High quality JPEG
                    "-y",
                    str(output_pattern),
                ],
                capture_output=True,
                text=True,
            )
            
            if result.returncode == 0:
                # Collect extracted frame paths
                for frame_path in sorted(output_dir.glob(f"{video_path.stem}_frame_*.jpg")):
                    extracted.append(str(frame_path))
                    
                logger.info(f"Extracted {len(extracted)} keyframes from {video_path.name}")
            else:
                logger.warning(f"Keyframe extraction failed: {result.stderr}")
                
        except FileNotFoundError:
            logger.error("FFmpeg not found. Please install FFmpeg.")
        except Exception as e:
            logger.error(f"Keyframe extraction failed: {e}")

        return extracted

    def _format_transcript_with_timestamps(self, segments: list[dict]) -> str:
        """Format transcript segments with timestamps."""
        lines = []
        for seg in segments:
            start_time = self._format_timestamp(seg["start"])
            end_time = self._format_timestamp(seg["end"])
            lines.append(f"[{start_time} - {end_time}] {seg['text']}")
        return "\n".join(lines)

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        """Format seconds as HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        
        if hours > 0:
            return f"{hours:02d}:{minutes:02d}:{secs:02d}"
        return f"{minutes:02d}:{secs:02d}"

