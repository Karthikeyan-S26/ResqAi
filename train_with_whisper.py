"""
RAPID-100 Whisper-Enhanced Training Pipeline
=============================================
Trains the ML model using Whisper-transcribed data for better real-world accuracy.

Pipeline:
1. Generate synthetic emergency call texts
2. Convert text to audio using TTS (Text-to-Speech)
3. Transcribe audio using Whisper (simulates real input)
4. Train ML model on Whisper transcriptions

This makes the model robust to Whisper's transcription quirks:
- Word substitutions, punctuation differences, hesitation words, etc.
"""

import os
import sys
import json
import random
import tempfile
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from datetime import datetime

# Add lib path for local Whisper
lib_path = Path(__file__).parent / "lib"
if lib_path.exists():
    sys.path.insert(0, str(lib_path))

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
AUDIO_DIR = BASE_DIR / "training_audio"
MODELS_DIR.mkdir(exist_ok=True)
AUDIO_DIR.mkdir(exist_ok=True)

# ============================================================================
# TEXT-TO-SPEECH ENGINE
# ============================================================================

class TTSEngine:
    """Text-to-Speech engine for generating training audio."""
    
    def __init__(self):
        self.engine_type = None
        self._init_engine()
    
    def _init_engine(self):
        """Initialize TTS engine (prefer pyttsx3 for WAV output, no ffmpeg needed)."""
        # Try pyttsx3 first (saves WAV directly, Whisper can read without ffmpeg)
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)  # Speed
            self.engine_type = 'pyttsx3'
            logger.info("✅ Using pyttsx3 for TTS (WAV output)")
            return
        except Exception as e:
            logger.warning(f"pyttsx3 not available: {e}")
        
        # Try gTTS (online, outputs mp3 - needs ffmpeg for Whisper)
        try:
            from gtts import gTTS
            self.engine_type = 'gtts'
            logger.info("✅ Using gTTS for TTS (requires ffmpeg)")
            return
        except Exception as e:
            logger.warning(f"gTTS not available: {e}")
        
        # Try edge-tts (Microsoft, good quality)
        try:
            import edge_tts
            self.engine_type = 'edge_tts'
            logger.info("✅ Using edge-tts for TTS")
            return
        except Exception as e:
            logger.warning(f"edge-tts not available: {e}")
        
        raise RuntimeError("No TTS engine available. Install: pip install gTTS or pip install pyttsx3")
    
    def synthesize(self, text: str, output_path: str) -> bool:
        """Convert text to audio file."""
        try:
            if self.engine_type == 'pyttsx3':
                # Use subprocess to avoid pyttsx3 hanging issues
                import subprocess
                import sys
                
                script = f'''
import pyttsx3
engine = pyttsx3.init()
engine.setProperty('rate', 150)
engine.save_to_file({repr(text)}, {repr(output_path)})
engine.runAndWait()
engine.stop()
'''
                result = subprocess.run(
                    [sys.executable, '-c', script],
                    timeout=30,  # 30 second timeout
                    capture_output=True
                )
                return os.path.exists(output_path)
            
            elif self.engine_type == 'gtts':
                from gtts import gTTS
                # gTTS saves as mp3, update extension
                if output_path.endswith('.wav'):
                    output_path = output_path.replace('.wav', '.mp3')
                # Use English for all (Tamil transliteration works in English)
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save(output_path)
                return os.path.exists(output_path)
            
            elif self.engine_type == 'edge_tts':
                import edge_tts
                import asyncio
                
                async def _synthesize():
                    communicate = edge_tts.Communicate(text, "en-IN-NeerjaNeural")
                    await communicate.save(output_path)
                
                asyncio.run(_synthesize())
                return os.path.exists(output_path)
                
        except Exception as e:
            logger.error(f"TTS synthesis failed: {e}")
            return False
    
    def get_audio_extension(self) -> str:
        """Get the file extension for the TTS output."""
        if self.engine_type == 'gtts':
            return '.mp3'
        return '.wav'

# ============================================================================
# WHISPER TRANSCRIPTION ENGINE
# ============================================================================

class WhisperEngine:
    """Whisper transcription engine with scipy audio loading (no ffmpeg needed)."""
    
    SAMPLE_RATE = 16000  # Whisper expects 16kHz
    
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model."""
        try:
            import whisper
            logger.info(f"Loading Whisper model: {self.model_size}")
            self.model = whisper.load_model(self.model_size)
            logger.info("✅ Whisper model loaded")
        except Exception as e:
            logger.error(f"Failed to load Whisper: {e}")
            raise
    
    def _load_audio_scipy(self, audio_path: str) -> np.ndarray:
        """Load audio file using scipy (no ffmpeg required for WAV)."""
        import scipy.io.wavfile as wav
        
        # Read WAV file
        sample_rate, audio = wav.read(audio_path)
        
        # Convert to float32 in range [-1, 1]
        if audio.dtype == np.int16:
            audio = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio = audio.astype(np.float32) / 2147483648.0
        elif audio.dtype == np.uint8:
            audio = (audio.astype(np.float32) - 128) / 128.0
        else:
            audio = audio.astype(np.float32)
        
        # Convert stereo to mono
        if len(audio.shape) == 2:
            audio = audio.mean(axis=1)
        
        # Resample to 16kHz if needed
        if sample_rate != self.SAMPLE_RATE:
            from scipy import signal
            num_samples = int(len(audio) * self.SAMPLE_RATE / sample_rate)
            audio = signal.resample(audio, num_samples)
        
        return audio.astype(np.float32)
    
    def transcribe(self, audio_path: str) -> str:
        """Transcribe audio file to text."""
        if not self.model:
            raise RuntimeError("Whisper model not loaded")
        
        # Load audio using scipy (bypasses ffmpeg requirement)
        audio = self._load_audio_scipy(audio_path)
        
        # Transcribe using numpy array
        result = self.model.transcribe(
            audio,
            fp16=False,
            verbose=False
        )
        return result["text"].strip()

# ============================================================================
# DATASET GENERATION
# ============================================================================

# Import from existing generator
from generate_dataset import (
    ACCIDENT_TEMPLATES, MEDICAL_TEMPLATES, FIRE_TEMPLATES, CRIME_TEMPLATES,
    fill_template, add_noise, SEVERITY_ADDITIONS
)

def generate_original_samples(n_per_category: int = 100) -> List[Dict]:
    """Generate original text samples."""
    samples = []
    
    category_templates = {
        "accident": ACCIDENT_TEMPLATES,
        "medical": MEDICAL_TEMPLATES,
        "fire": FIRE_TEMPLATES,
        "crime": CRIME_TEMPLATES
    }
    
    for category, templates in category_templates.items():
        for i in range(n_per_category):
            template = random.choice(templates)
            text = fill_template(template)
            
            # Assign severity
            severity = random.choices([1, 2, 3, 4, 5], weights=[5, 10, 30, 35, 20])[0]
            
            # Add severity-appropriate additions
            if severity in SEVERITY_ADDITIONS:
                text += random.choice(SEVERITY_ADDITIONS[severity])
            
            # Add noise to some samples
            if random.random() < 0.3:
                text = add_noise(text, noise_level=0.5)
            
            samples.append({
                "original_text": text,
                "category": category,
                "severity": severity
            })
    
    random.shuffle(samples)
    return samples

# ============================================================================
# WHISPER ROUND-TRIP PIPELINE
# ============================================================================

def create_whisper_dataset(
    samples: List[Dict],
    tts_engine: TTSEngine,
    whisper_engine: WhisperEngine,
    batch_size: int = 50,
    progress_callback=None
) -> List[Dict]:
    """
    Create training dataset by:
    1. Converting text to audio (TTS)
    2. Transcribing audio with Whisper
    3. Using Whisper output as training data
    """
    whisper_samples = []
    total = len(samples)
    
    # Get proper audio extension (mp3 for gTTS, wav for others)
    audio_ext = tts_engine.get_audio_extension()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        for i, sample in enumerate(samples):
            try:
                # Generate audio file with correct extension
                audio_path = os.path.join(temp_dir, f"sample_{i}{audio_ext}")
                
                # TTS - if gTTS changes extension internally, get actual path
                tts_result = tts_engine.synthesize(sample["original_text"], audio_path)
                
                # gTTS converts .wav to .mp3 internally, so check actual file
                actual_audio_path = audio_path
                if not os.path.exists(audio_path):
                    # Try alternate extension
                    alt_path = audio_path.replace('.wav', '.mp3') if audio_path.endswith('.wav') else audio_path.replace('.mp3', '.wav')
                    if os.path.exists(alt_path):
                        actual_audio_path = alt_path
                
                if not tts_result or not os.path.exists(actual_audio_path):
                    # If TTS fails, use original text
                    whisper_samples.append({
                        "text": sample["original_text"],
                        "category": sample["category"],
                        "severity": sample["severity"],
                        "source": "original"
                    })
                    continue
                
                # Transcribe with Whisper
                transcribed_text = whisper_engine.transcribe(actual_audio_path)
                
                whisper_samples.append({
                    "text": transcribed_text,
                    "original_text": sample["original_text"],
                    "category": sample["category"],
                    "severity": sample["severity"],
                    "source": "whisper"
                })
                
                # Clean up audio file
                if os.path.exists(actual_audio_path):
                    os.remove(actual_audio_path)
                
            except Exception as e:
                logger.warning(f"Sample {i} failed: {e}")
                # Fallback to original text
                whisper_samples.append({
                    "text": sample["original_text"],
                    "category": sample["category"],
                    "severity": sample["severity"],
                    "source": "fallback"
                })
            
            # Progress update
            if progress_callback and (i + 1) % batch_size == 0:
                progress_callback(i + 1, total)
            elif (i + 1) % 50 == 0:
                logger.info(f"Processed {i + 1}/{total} samples")
    
    return whisper_samples

# ============================================================================
# MODEL TRAINING
# ============================================================================

def preprocess_text(text: str) -> str:
    """Preprocess text for training."""
    import re
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'[^\w\s\'\-]', ' ', text)
    text = ' '.join(text.split())
    return text

def train_models(samples: List[Dict]) -> Dict:
    """Train category and severity classifiers."""
    
    # Prepare data
    texts = [preprocess_text(s["text"]) for s in samples]
    categories = [s["category"] for s in samples]
    severities = [s["severity"] for s in samples]
    
    # Split data
    X_train, X_test, y_cat_train, y_cat_test, y_sev_train, y_sev_test = train_test_split(
        texts, categories, severities,
        test_size=0.2,
        random_state=42,
        stratify=categories
    )
    
    logger.info(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    
    # Train category classifier
    logger.info("Training category classifier...")
    category_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )),
        ('classifier', RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        ))
    ])
    
    category_pipeline.fit(X_train, y_cat_train)
    y_cat_pred = category_pipeline.predict(X_test)
    cat_accuracy = accuracy_score(y_cat_test, y_cat_pred)
    logger.info(f"Category Accuracy: {cat_accuracy:.2%}")
    
    # Train severity classifier
    logger.info("Training severity classifier...")
    severity_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )),
        ('classifier', GradientBoostingClassifier(
            n_estimators=150,
            max_depth=10,
            learning_rate=0.1,
            random_state=42
        ))
    ])
    
    severity_pipeline.fit(X_train, y_sev_train)
    y_sev_pred = severity_pipeline.predict(X_test)
    sev_accuracy = accuracy_score(y_sev_test, y_sev_pred)
    logger.info(f"Severity Accuracy: {sev_accuracy:.2%}")
    
    # Save models
    joblib.dump(category_pipeline, MODELS_DIR / "category_classifier.joblib")
    joblib.dump(severity_pipeline, MODELS_DIR / "severity_classifier.joblib")
    logger.info(f"✅ Models saved to {MODELS_DIR}")
    
    # Save metadata
    metadata = {
        "trained_at": datetime.now().isoformat(),
        "training_method": "whisper_round_trip",
        "total_samples": len(samples),
        "whisper_samples": len([s for s in samples if s.get("source") == "whisper"]),
        "category_accuracy": cat_accuracy,
        "severity_accuracy": sev_accuracy,
        "categories": list(set(categories)),
        "severity_levels": list(set(severities))
    }
    
    with open(MODELS_DIR / "model_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Print detailed report
    print("\n" + "=" * 60)
    print("📊 Category Classification Report")
    print("=" * 60)
    print(classification_report(y_cat_test, y_cat_pred))
    
    print("\n" + "=" * 60)
    print("📊 Severity Classification Report")
    print("=" * 60)
    print(classification_report(y_sev_test, y_sev_pred))
    
    return metadata

# ============================================================================
# MAIN TRAINING FUNCTION
# ============================================================================

def run_whisper_training(
    samples_per_category: int = 150,
    whisper_model: str = "base",
    save_dataset: bool = True
):
    """
    Run the complete Whisper-enhanced training pipeline.
    
    Args:
        samples_per_category: Number of samples per emergency category
        whisper_model: Whisper model size (tiny, base, small, medium)
        save_dataset: Whether to save the Whisper-transcribed dataset
    """
    print("=" * 60)
    print("🚨 RAPID-100 Whisper-Enhanced Training Pipeline")
    print("=" * 60)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🎯 Samples per category: {samples_per_category}")
    print(f"🎤 Whisper model: {whisper_model}")
    print("=" * 60)
    
    # Step 1: Initialize engines
    print("\n📌 Step 1: Initializing engines...")
    try:
        tts_engine = TTSEngine()
    except Exception as e:
        logger.error(f"TTS initialization failed: {e}")
        print("\n⚠️  TTS not available. Installing pyttsx3...")
        os.system("pip install pyttsx3")
        tts_engine = TTSEngine()
    
    whisper_engine = WhisperEngine(model_size=whisper_model)
    
    # Step 2: Generate original samples
    print(f"\n📌 Step 2: Generating {samples_per_category * 4} original samples...")
    original_samples = generate_original_samples(samples_per_category)
    print(f"   ✅ Generated {len(original_samples)} samples")
    
    # Step 3: Create Whisper round-trip dataset
    print(f"\n📌 Step 3: Creating Whisper round-trip dataset...")
    print("   This will: Text → TTS Audio → Whisper Transcription")
    print("   This may take several minutes...")
    
    whisper_samples = create_whisper_dataset(
        original_samples, 
        tts_engine, 
        whisper_engine
    )
    
    whisper_count = len([s for s in whisper_samples if s.get("source") == "whisper"])
    print(f"   ✅ Created {len(whisper_samples)} samples ({whisper_count} via Whisper)")
    
    # Step 4: Save dataset if requested
    if save_dataset:
        dataset_path = DATA_DIR / "whisper_training_dataset.json"
        with open(dataset_path, 'w', encoding='utf-8') as f:
            json.dump(whisper_samples, f, indent=2, ensure_ascii=False)
        print(f"\n📌 Step 4: Saved dataset to {dataset_path}")
    
    # Step 5: Train models
    print("\n📌 Step 5: Training ML models on Whisper data...")
    metadata = train_models(whisper_samples)
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"📊 Total samples: {metadata['total_samples']}")
    print(f"🎤 Whisper-transcribed: {metadata['whisper_samples']}")
    print(f"📈 Category Accuracy: {metadata['category_accuracy']:.2%}")
    print(f"📈 Severity Accuracy: {metadata['severity_accuracy']:.2%}")
    print(f"💾 Models saved to: {MODELS_DIR}")
    print("=" * 60)
    
    return metadata

# ============================================================================
# QUICK TRAINING (Without TTS - uses augmentation)
# ============================================================================

def run_quick_whisper_training(samples_per_category: int = 200):
    """
    Quick training that simulates Whisper output without TTS.
    Uses text augmentation to mimic Whisper transcription patterns.
    """
    print("=" * 60)
    print("🚨 RAPID-100 Quick Whisper-Style Training")
    print("=" * 60)
    print("Using text augmentation to simulate Whisper output")
    print("=" * 60)
    
    # Generate samples
    original_samples = generate_original_samples(samples_per_category)
    
    # Augment to simulate Whisper patterns
    augmented_samples = []
    for sample in original_samples:
        # Original
        augmented_samples.append({
            "text": sample["original_text"],
            "category": sample["category"],
            "severity": sample["severity"],
            "source": "original"
        })
        
        # Whisper-style augmentation
        whisper_text = simulate_whisper_output(sample["original_text"])
        augmented_samples.append({
            "text": whisper_text,
            "category": sample["category"],
            "severity": sample["severity"],
            "source": "augmented"
        })
    
    random.shuffle(augmented_samples)
    
    # Train
    print(f"\n📊 Training on {len(augmented_samples)} samples...")
    metadata = train_models(augmented_samples)
    
    print("\n✅ Quick training complete!")
    return metadata

def simulate_whisper_output(text: str) -> str:
    """
    Simulate Whisper transcription patterns:
    - Remove punctuation sometimes
    - Add hesitation words
    - Common word substitutions
    - Capitalization changes
    """
    import re
    
    # Lowercase sometimes
    if random.random() < 0.5:
        text = text.lower()
    
    # Remove some punctuation
    if random.random() < 0.3:
        text = re.sub(r'[!?]', '', text)
    
    # Add hesitation words
    hesitations = ["um", "uh", "like", "you know"]
    if random.random() < 0.2:
        words = text.split()
        pos = random.randint(0, len(words))
        words.insert(pos, random.choice(hesitations))
        text = ' '.join(words)
    
    # Common Whisper substitutions
    substitutions = {
        "road": ["rode", "road"],
        "hear": ["here", "hear"],
        "their": ["there", "their"],
        "too": ["to", "too"],
        "please": ["please", "pls"],
    }
    
    for word, replacements in substitutions.items():
        if word in text.lower() and random.random() < 0.2:
            text = re.sub(rf'\b{word}\b', random.choice(replacements), text, flags=re.IGNORECASE)
    
    # Remove double spaces
    text = ' '.join(text.split())
    
    return text

# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="RAPID-100 Whisper-Enhanced Training")
    parser.add_argument("--mode", choices=["full", "quick"], default="quick",
                       help="Training mode: 'full' uses TTS+Whisper, 'quick' uses augmentation")
    parser.add_argument("--samples", type=int, default=150,
                       help="Samples per category (default: 150)")
    parser.add_argument("--whisper-model", type=str, default="base",
                       help="Whisper model size (default: base)")
    
    args = parser.parse_args()
    
    if args.mode == "full":
        run_whisper_training(
            samples_per_category=args.samples,
            whisper_model=args.whisper_model
        )
    else:
        run_quick_whisper_training(samples_per_category=args.samples)
