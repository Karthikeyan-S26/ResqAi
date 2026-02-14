"""
RAPID-100 Audio Processing Pipeline
====================================
Handles audio file processing and speech-to-text conversion using OpenAI Whisper.
Includes noise handling and support for mixed English/Tamil speech.
"""

import sys
import os
import tempfile
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import warnings

# Add local lib folder to path for Whisper
lib_path = Path(__file__).parent / "lib"
if lib_path.exists():
    sys.path.insert(0, str(lib_path))

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# WHISPER SPEECH-TO-TEXT ENGINE
# ============================================================================

class WhisperTranscriber:
    """
    Speech-to-text transcription using OpenAI Whisper.
    Handles noisy audio and mixed English/Tamil speech.
    """
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper model.
        
        Args:
            model_size: Whisper model size (tiny, base, small, medium, large)
                       - tiny: Fastest, lowest accuracy
                       - base: Good balance (recommended for demo)
                       - small: Better accuracy, slower  
                       - medium/large: Best accuracy, requires more resources
        """
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model (lazy loading for efficiency)."""
        try:
            import whisper
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size)
            logger.info("✅ Whisper model loaded successfully")
        except ImportError:
            logger.error("❌ Whisper not installed. Run: pip install openai-whisper")
            raise
        except Exception as e:
            logger.error(f"❌ Failed to load Whisper model: {e}")
            raise
    
    def transcribe(
        self,
        audio_path: str,
        language: Optional[str] = None,
        task: str = "transcribe"
    ) -> Dict[str, Any]:
        """
        Transcribe audio file to text.
        
        Args:
            audio_path: Path to audio file
            language: Language code (None for auto-detection)
                     Use 'en' for English, 'ta' for Tamil
            task: 'transcribe' or 'translate' (translate to English)
        
        Returns:
            Dict with transcription results including text, language, segments
        """
        if not self.model:
            self._load_model()
        
        logger.info(f"Transcribing: {audio_path}")
        
        try:
            # Transcribe with Whisper
            result = self.model.transcribe(
                audio_path,
                language=language,
                task=task,
                fp16=False,  # Use FP32 for CPU compatibility
                verbose=False
            )
            
            return {
                "success": True,
                "text": result["text"].strip(),
                "language": result.get("language", "unknown"),
                "segments": result.get("segments", []),
                "duration": self._get_audio_duration(audio_path)
            }
            
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return {
                "success": False,
                "text": "",
                "error": str(e)
            }
    
    def _get_audio_duration(self, audio_path: str) -> float:
        """Get audio file duration in seconds."""
        try:
            import librosa
            duration = librosa.get_duration(path=audio_path)
            return round(duration, 2)
        except:
            return 0.0

# ============================================================================
# AUDIO FILE PROCESSOR
# ============================================================================

class AudioProcessor:
    """
    Handles audio file validation, preprocessing, and format conversion.
    """
    
    SUPPORTED_FORMATS = {'.wav', '.mp3', '.ogg', '.flac', '.m4a', '.webm', '.wma'}
    MAX_DURATION_SECONDS = 180  # 3 minutes max
    
    def __init__(self, upload_dir: str = None):
        """Initialize audio processor."""
        self.upload_dir = Path(upload_dir) if upload_dir else Path("uploads")
        self.upload_dir.mkdir(exist_ok=True)
    
    def validate_file(self, filepath: str) -> Tuple[bool, str]:
        """
        Validate audio file.
        
        Returns:
            Tuple of (is_valid, message)
        """
        path = Path(filepath)
        
        # Check if file exists
        if not path.exists():
            return False, "File does not exist"
        
        # Check file extension
        if path.suffix.lower() not in self.SUPPORTED_FORMATS:
            return False, f"Unsupported format. Supported: {', '.join(self.SUPPORTED_FORMATS)}"
        
        # Check file size (max 50MB)
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > 50:
            return False, f"File too large ({file_size_mb:.1f}MB). Maximum: 50MB"
        
        return True, "File validation passed"
    
    def preprocess_audio(self, input_path: str, output_path: str = None) -> str:
        """
        Preprocess audio file for optimal Whisper transcription.
        - Converts to WAV format
        - Resamples to 16kHz (Whisper's expected sample rate)
        - Converts to mono
        
        Args:
            input_path: Path to input audio file
            output_path: Optional output path (creates temp file if not provided)
        
        Returns:
            Path to preprocessed audio file
        """
        try:
            import librosa
            import soundfile as sf
            
            logger.info(f"Preprocessing audio: {input_path}")
            
            # Load audio (librosa handles format conversion automatically)
            audio, sr = librosa.load(input_path, sr=16000, mono=True)
            
            # Check duration
            duration = len(audio) / sr
            if duration > self.MAX_DURATION_SECONDS:
                logger.warning(f"Audio too long ({duration:.1f}s), truncating to {self.MAX_DURATION_SECONDS}s")
                audio = audio[:int(self.MAX_DURATION_SECONDS * sr)]
            
            # Create output path if not provided
            if output_path is None:
                output_path = tempfile.mktemp(suffix='.wav', dir=str(self.upload_dir))
            
            # Save preprocessed audio
            sf.write(output_path, audio, sr)
            logger.info(f"✅ Audio preprocessed: {output_path}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Audio preprocessing error: {e}")
            # Return original file if preprocessing fails
            return input_path
    
    def apply_noise_reduction(self, audio_path: str) -> str:
        """
        Apply basic noise reduction to audio.
        Uses spectral gating technique.
        
        Note: This is a simple implementation. For production,
        consider using more advanced noise reduction libraries.
        """
        try:
            import librosa
            import soundfile as sf
            import numpy as np
            
            # Load audio
            audio, sr = librosa.load(audio_path, sr=16000)
            
            # Simple noise reduction using spectral subtraction
            # Estimate noise from first 0.5 seconds (assuming it's relatively quiet)
            noise_sample = audio[:int(0.5 * sr)]
            noise_profile = np.mean(np.abs(noise_sample))
            
            # Reduce noise (simple threshold-based approach)
            audio_clean = np.where(
                np.abs(audio) < noise_profile * 1.5,
                audio * 0.1,  # Reduce quiet parts (likely noise)
                audio
            )
            
            # Normalize
            audio_clean = audio_clean / np.max(np.abs(audio_clean)) * 0.9
            
            # Save cleaned audio
            output_path = audio_path.replace('.wav', '_clean.wav')
            sf.write(output_path, audio_clean, sr)
            
            return output_path
            
        except Exception as e:
            logger.warning(f"Noise reduction failed: {e}")
            return audio_path

# ============================================================================
# MAIN TRANSCRIPTION PIPELINE
# ============================================================================

class EmergencyCallProcessor:
    """
    Main pipeline for processing emergency call audio.
    Combines audio processing and transcription.
    """
    
    def __init__(self, whisper_model: str = "base"):
        """
        Initialize emergency call processor.
        
        Args:
            whisper_model: Whisper model size to use
        """
        self.audio_processor = AudioProcessor()
        self.transcriber = None
        self.whisper_model = whisper_model
    
    def _ensure_transcriber(self):
        """Lazy loading of transcriber."""
        if self.transcriber is None:
            self.transcriber = WhisperTranscriber(self.whisper_model)
    
    def process_audio(
        self,
        audio_path: str,
        apply_noise_reduction: bool = True
    ) -> Dict[str, Any]:
        """
        Process emergency call audio file.
        
        Args:
            audio_path: Path to audio file
            apply_noise_reduction: Whether to apply noise reduction
        
        Returns:
            Dict with processing results
        """
        # Validate file
        is_valid, message = self.audio_processor.validate_file(audio_path)
        if not is_valid:
            return {
                "success": False,
                "error": message
            }
        
        # Preprocess audio
        processed_path = self.audio_processor.preprocess_audio(audio_path)
        
        # Apply noise reduction if requested
        if apply_noise_reduction:
            processed_path = self.audio_processor.apply_noise_reduction(processed_path)
        
        # Transcribe
        self._ensure_transcriber()
        result = self.transcriber.transcribe(processed_path)
        
        # Add original file info
        result["original_file"] = str(Path(audio_path).name)
        
        return result

# ============================================================================
# FALLBACK TEXT-BASED PROCESSING
# ============================================================================

def process_text_input(text: str) -> Dict[str, Any]:
    """
    Process direct text input (for testing without audio).
    
    Args:
        text: Emergency call transcript text
    
    Returns:
        Dict formatted like transcription result
    """
    return {
        "success": True,
        "text": text.strip(),
        "language": "en",
        "segments": [],
        "duration": 0,
        "source": "text_input"
    }

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("🎙 RAPID-100 Audio Processing Pipeline")
    print("=" * 50)
    
    # Test with sample text (since we may not have audio files)
    test_texts = [
        "There's been a terrible accident on MG Road!",
        "My father is having a heart attack! Please send help!",
        "Fire! The building is on fire! People are trapped!",
    ]
    
    print("\n📝 Testing text input processing:")
    for text in test_texts:
        result = process_text_input(text)
        print(f"\n   Input: \"{text}\"")
        print(f"   Status: {'✅ Success' if result['success'] else '❌ Failed'}")
    
    # Test audio processor initialization
    print("\n🔧 Testing audio processor:")
    processor = AudioProcessor()
    print(f"   Upload directory: {processor.upload_dir}")
    print(f"   Supported formats: {', '.join(processor.SUPPORTED_FORMATS)}")
    
    # Note about Whisper
    print("\n⚠️  Note: Whisper model loading requires the openai-whisper package.")
    print("   Run: pip install openai-whisper")
    print("   First run will download the model (~140MB for 'base').")
    
    print("\n✅ Audio processing pipeline ready!")
