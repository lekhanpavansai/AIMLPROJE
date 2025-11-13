from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

try:  # pragma: no cover - optional dependency guard
    import whisper
except ImportError:  # pragma: no cover
    whisper = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency guard
    import numpy as np
    import soundfile as sf
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]
    sf = None  # type: ignore[assignment]

try:  # pragma: no cover - optional dependency guard
    import librosa
except ImportError:  # pragma: no cover
    librosa = None  # type: ignore[assignment]

from unified_pipeline.core_types import SpeechSegment, TranscriptSegment
from unified_pipeline.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(slots=True)
class ASRConfig:
    backend: str = "whisper"
    model_path: Optional[str] = None
    language: str | None = None
    device: str = "cuda"
    enable_punctuation: bool = True


@dataclass(slots=True)
class PunctuationConfig:
    model_path: Optional[str] = None
    device: str = "cuda"
    enabled: bool = True


class ASRPipeline:
    """Dispatch transcription to configured backend."""

    def __init__(
        self,
        config: ASRConfig | None = None,
        punctuation_config: PunctuationConfig | None = None,
    ) -> None:
        self.config = config or ASRConfig()
        self.punctuation_config = punctuation_config or PunctuationConfig()
        self._model = None
        self._punct_model = None

    def _ensure_model(self) -> None:
        if self._model is not None:
            return

        if self.config.backend == "whisper":
            self._load_whisper()
        else:
            log.warning("asr.backend.unsupported", backend=self.config.backend)

    def _load_whisper(self) -> None:
        if whisper is None:
            log.warning("asr.whisper.unavailable", reason="whisper_not_installed")
            return

        model_id = self.config.model_path or "large-v3"
        log.info("asr.whisper.loading", model=model_id)
        try:
            self._model = whisper.load_model(model_id, device=self.config.device)
            log.info("asr.whisper.loaded", model=model_id)
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("asr.whisper.load_failed", error=str(exc))
            self._model = None

    def _apply_punctuation(self, text: str) -> str:
        if not self.config.enable_punctuation or not self.punctuation_config.enabled:
            return text
        if self._punct_model is None:
            self._load_punctuation_model()
        if self._punct_model is None:
            return text
        log.warning("asr.punctuation.fallback_stub", reason="punctuation_model_not_integrated")
        return text

    def _load_punctuation_model(self) -> None:
        if not self.punctuation_config.model_path:
            log.warning("asr.punctuation.unconfigured", reason="missing_model_path")
            return
        model_path = Path(self.punctuation_config.model_path)
        if not model_path.exists():
            log.warning("asr.punctuation.missing_model", path=str(model_path))
            return
        log.warning("asr.punctuation.fallback_stub", reason="loading_not_implemented")
        self._punct_model = None

    async def transcribe(self, segments: Iterable[SpeechSegment]) -> List[TranscriptSegment]:
        self._ensure_model()
        transcripts: List[TranscriptSegment] = []

        for segment in segments:
            text, confidence = await self._transcribe_segment(segment)
            text = self._apply_punctuation(text)
            transcripts.append(
                TranscriptSegment(
                    speaker_label=segment.speaker_id,
                    start_s=segment.start_s,
                    end_s=segment.end_s,
                    text=text,
                    confidence=confidence,
                )
            )

        return transcripts

    async def _transcribe_segment(self, segment: SpeechSegment) -> tuple[str, float]:
        if self._model is None:
            log.warning("asr.segment.fallback", reason="model_not_available")
            return "[transcription pending]", segment.confidence

        if self.config.backend == "whisper":
            return await self._transcribe_whisper(segment)

        log.warning("asr.segment.unsupported_backend", backend=self.config.backend)
        return "[transcription pending]", segment.confidence

    async def _transcribe_whisper(self, segment: SpeechSegment) -> tuple[str, float]:
        """Transcribe a speech segment using Whisper."""
        if self._model is None:
            return "[transcription pending]", segment.confidence

        # Get audio path from segment metadata
        audio_path = segment.metadata.get("audio_path")
        if not audio_path:
            log.warning("asr.whisper.no_audio_path", reason="audio_path_not_in_metadata")
            return "[transcription pending]", segment.confidence

        audio_path = Path(audio_path)
        if not audio_path.exists():
            log.warning("asr.whisper.audio_not_found", path=str(audio_path))
            return "[transcription pending]", segment.confidence

        try:
            # Load audio file
            if sf is None:
                log.warning("asr.whisper.soundfile_unavailable", reason="soundfile_not_installed")
                return "[transcription pending]", segment.confidence

            samples, sample_rate = sf.read(audio_path)
            
            # Convert to mono if stereo
            if samples.ndim > 1:
                samples = np.mean(samples, axis=1)
            
            # Extract segment based on timestamps
            start_sample = int(segment.start_s * sample_rate)
            end_sample = int(segment.end_s * sample_rate)
            segment_audio = samples[start_sample:end_sample]
            
            # Resample to 16kHz if needed (Whisper expects 16kHz)
            if sample_rate != 16000:
                if librosa is None:
                    log.warning("asr.whisper.librosa_unavailable", reason="librosa_not_installed")
                    return "[transcription pending]", segment.confidence
                segment_audio = librosa.resample(segment_audio, orig_sr=sample_rate, target_sr=16000)
            
            # Transcribe with Whisper
            result = self._model.transcribe(
                segment_audio,
                language=self.config.language,
                task="transcribe",
                fp16=False if self.config.device == "cpu" else True,
            )
            
            text = result.get("text", "").strip()
            # Get average log probability as confidence
            segments = result.get("segments", [])
            if segments:
                avg_logprob = sum(s.get("avg_logprob", -1.0) for s in segments) / len(segments)
                confidence = max(0.0, min(1.0, (avg_logprob + 1.0) / 2.0))  # Normalize to 0-1
            else:
                confidence = segment.confidence
            
            log.info(
                "asr.whisper.transcribed",
                segment_start=segment.start_s,
                segment_end=segment.end_s,
                text_length=len(text),
                confidence=confidence,
            )
            
            return text, confidence
            
        except Exception as exc:
            log.exception("asr.whisper.transcription_failed", error=str(exc))
            return "[transcription failed]", segment.confidence


