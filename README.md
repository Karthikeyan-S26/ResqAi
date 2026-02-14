# 🚨 RAPID-100 - AI Emergency Call Triage System

<div align="center">

![RAPID-100 Banner](https://img.shields.io/badge/RAPID--100-Emergency%20Triage-red?style=for-the-badge&logo=emergency)
![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-REST%20API-green?style=flat-square&logo=flask)
![AI](https://img.shields.io/badge/AI-Whisper%20%2B%20ML-purple?style=flat-square&logo=openai)

**An AI-powered emergency call triage system that converts speech to text, classifies emergencies, assigns priorities, and routes to appropriate departments.**

</div>

---

## 📋 Table of Contents

- [Features](#-features)
- [Demo Flow](#-demo-flow)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Detailed Setup](#-detailed-setup)
- [Usage Guide](#-usage-guide)
- [API Reference](#-api-reference)
- [Training the Model](#-training-the-model)
- [Testing](#-testing)
- [Architecture](#-architecture)
- [Troubleshooting](#-troubleshooting)

---

## ✨ Features

### 🎙 Speech-to-Text
- **OpenAI Whisper** integration for accurate transcription
- Handles noisy audio and poor quality recordings
- Supports multiple audio formats (WAV, MP3, OGG, FLAC, M4A, WebM)

### 🧠 AI Classification
- **4 Emergency Categories**: Accident, Medical, Fire, Crime
- **5 Severity Levels**: Low → Moderate → High → Severe → Critical
- Hybrid ML + keyword-based approach for robust detection
- Supports mixed English + Tamil (transliterated) speech
- **Explainable AI**: Every decision includes human-readable explanation

### ⚠️ Risk Assessment (NEW)
- Automatically detects risk indicators:
  - 🔫 Weapon present
  - 👥 Multiple victims
  - 🚪 Entrapment/trapped persons
  - ☣️ Hazardous materials
  - 👶 Vulnerable persons (children, elderly, pregnant)
  - 📈 Escalating situations
- Auto-upgrades severity based on detected risks

### 📍 Location Intelligence (NEW)
- Extracts location type (residential, commercial, public, etc.)
- Identifies mentioned places and landmarks
- Helps dispatchers locate incident faster

### 📡 Smart Routing
- Automatic department dispatch based on emergency type
- Multi-department dispatch for critical emergencies
- Priority scoring system for queue management

| Emergency Type | Primary Department | Severity Threshold |
|---------------|-------------------|-------------------|
| Accident | 🚑 Ambulance | 4+ adds Police |
| Medical | 🚑 Ambulance | 5 = All services |
| Fire | 🚒 Fire Dept | 3+ adds Ambulance |
| Crime | 🚓 Police | 4+ adds Ambulance |

### 📝 Dispatcher Support (NEW)
- Key details extraction (bleeding, trapped, unconscious, etc.)
- Dispatcher notes with special alerts
- Confidence scores for transparency
- Structured summaries for quick assessment

### 🖥 Live Dashboard
- Real-time emergency processing
- Audio upload, text input, or live recording
- Call history with filtering
- Statistics and analytics

---

## 🎯 Demo Flow

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  📞 Audio/Text  │ ──▶ │  🎙 Whisper     │ ──▶ │  📝 Transcript  │
│     Input       │     │  Transcription  │     │                 │
└─────────────────┘     └─────────────────┘     └────────┬────────┘
                                                         │
                                                         ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  🖥 Dashboard   │ ◀── │  📡 Routing     │ ◀── │  🧠 ML          │
│    Display      │     │  + Priority     │     │  Classification │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

1. **Upload/Stream Audio** → User provides emergency call recording
2. **Speech to Text** → Whisper converts audio to transcript
3. **Emergency Classification** → ML model detects category
4. **Priority Assignment** → Severity calculated (1-5)
5. **Department Routing** → Appropriate services selected
6. **Dashboard Display** → Results shown instantly

---

## 📁 Project Structure

```
RAPID-100/
├── 📄 app.py                 # Flask REST API server
├── 📄 config.py              # Configuration settings
├── 📄 audio_processor.py     # Whisper speech-to-text
├── 📄 classifier.py          # Emergency classification & routing
├── 📄 database.py            # SQLite database manager
├── 📄 generate_dataset.py    # Synthetic data generator
├── 📄 train_model.py         # ML model training
├── 📄 test_system.py         # Automated tests
├── 📄 setup.py               # Quick setup script
├── 📄 requirements.txt       # Python dependencies
├── 📄 README.md              # This file
│
├── 📂 data/                  # Training datasets
│   ├── emergency_calls_dataset.csv
│   └── emergency_calls_dataset.json
│
├── 📂 models/                # Trained ML models
│   ├── category_classifier.joblib
│   ├── severity_classifier.joblib
│   └── model_metadata.json
│
├── 📂 uploads/               # Uploaded audio files
│
├── 📂 templates/             # HTML templates
│   └── index.html
│
└── 📂 static/                # Frontend assets
    ├── css/style.css
    └── js/app.js
```

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Backend** | Python Flask (REST API) |
| **Speech-to-Text** | OpenAI Whisper |
| **ML Classification** | Scikit-learn (TF-IDF + Random Forest) |
| **Database** | SQLite |
| **Frontend** | HTML5, CSS3, JavaScript |
| **Audio Processing** | Librosa, Soundfile |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- FFmpeg (for audio processing - optional but recommended)

### One-Command Setup

```bash
# Clone or navigate to project directory
cd RAPID-100

# Run automated setup
python setup.py
```

This will:
1. ✅ Create necessary directories
2. ✅ Install dependencies
3. ✅ Generate training data
4. ✅ Train ML models
5. ✅ Initialize database

### Start the Server

```bash
python app.py
```

### Open Dashboard

Navigate to: **http://localhost:5000**

---

## 📖 Detailed Setup

### Step 1: Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install requirements
pip install -r requirements.txt
```

### Step 2: Generate Training Dataset

```bash
python generate_dataset.py
```

This creates 1200 synthetic emergency call transcripts with:
- 4 categories (300 each)
- Mixed English + Tamil phrases
- Varied severity levels
- Simulated noise/static

### Step 3: Train ML Models

```bash
python train_model.py
```

Trains two classifiers:
- **Category Classifier**: TF-IDF + Random Forest
- **Severity Classifier**: TF-IDF + Gradient Boosting

Expected accuracy: ~85-95%

### Step 4: Initialize Database

```bash
python database.py
```

Creates SQLite database with emergency calls table.

### Step 5: Start Server

```bash
python app.py
```

Server runs at `http://localhost:5000`

---

## 📱 Usage Guide

### Web Dashboard

1. **Audio Upload**: Drag & drop or click to upload audio file
2. **Text Input**: Type emergency transcript directly
3. **Live Recording**: Record directly from browser (requires microphone permission)
4. **Process**: Click "Process Emergency" to analyze
5. **View Results**: See category, severity, and department routing
6. **Dispatch**: Mark as dispatched to update status

### API Usage

```python
import requests

# Process text
response = requests.post(
    "http://localhost:5000/api/process/text",
    json={"text": "There's been an accident on MG Road!"}
)
result = response.json()
print(result)

# Process audio
with open("emergency_call.wav", "rb") as f:
    response = requests.post(
        "http://localhost:5000/api/process/audio",
        files={"audio": f}
    )
```

---

## 🔌 API Reference

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `POST` | `/api/process/audio` | Process audio file |
| `POST` | `/api/process/text` | Process text input |
| `GET` | `/api/calls` | Get call history |
| `GET` | `/api/calls/<id>` | Get specific call |
| `PUT` | `/api/calls/<id>/status` | Update call status |
| `GET` | `/api/stats` | Get statistics |
| `POST` | `/api/classify/preview` | Preview classification (no save) |

### Response Format

```json
{
  "success": true,
  "result": {
    "triage_id": "RAPID-20260213142055-1234",
    "classification": {
      "category": "medical",
      "category_confidence": 0.95,
      "severity": 4,
      "matched_keywords": ["heart attack", "not breathing"],
      "severity_indicators": ["heart attack", "not breathing"],
      "explanation": "Classified as MEDICAL based on: heart attack, not breathing. Severity SEVERE due to: heart attack"
    },
    "routing": {
      "departments": [
        {"name": "Ambulance", "icon": "🚑", "contact": "108"}
      ],
      "severity_label": "Severe",
      "expected_response_time": "5-10 mins",
      "priority_score": 83
    },
    "risk_assessment": {
      "detected_risks": [{"type": "Vulnerable Person", "indicators": ["elderly"]}],
      "risk_count": 1,
      "severity_modifier": 1,
      "high_risk": false
    },
    "location": {
      "location_type": "residential",
      "mentioned_places": ["house", "anna nagar"],
      "has_location": true
    },
    "key_details": ["Respiratory distress", "Urgent caller tone"],
    "summary": {
      "headline": "SEVERE MEDICAL EMERGENCY",
      "action": "Dispatching: Ambulance",
      "dispatcher_notes": ["Priority: Vulnerable person involved"],
      "confidence": "95% confidence"
    }
  }
}
```

### New Features in v1.1

| Feature | Description |
|---------|-------------|
| **Risk Assessment** | Detects weapons, multiple victims, entrapment, hazmat, vulnerable persons |
| **Location Extraction** | Identifies location type and mentioned places |
| **Explainability** | Human-readable explanations for all decisions |
| **Dispatcher Notes** | Special alerts and priority indicators |
| **Severity Auto-Upgrade** | Automatically increases severity based on risk factors |
| **Key Details** | Extracts actionable information like bleeding, trapped, etc. |

---

## 🧪 Testing

### Run Automated Tests

```bash
python test_system.py
```

Tests:
- API health check
- Text classification for 8 test cases
- Category accuracy verification
- Severity threshold checking
- Call history retrieval
- Statistics endpoint

### Sample Test Cases

```python
# Critical Medical
"My father is having a heart attack! He's not breathing!"
→ Category: MEDICAL | Severity: 5 (Critical) | Dispatch: 🚑🚒🚓

# Fire Emergency
"FIRE! Building burning! People trapped!"
→ Category: FIRE | Severity: 5 (Critical) | Dispatch: 🚒🚑

# Tamil Mixed
"En amma mayangi vizhundhanga! Ambulance anuppunga!"
→ Category: MEDICAL | Severity: 4 (Severe) | Dispatch: 🚑
```

---

## 🏗 Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                          FRONTEND                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐         │
│  │ Audio Upload │  │ Text Input   │  │ Live Record  │         │
│  └──────▲───────┘  └──────▲───────┘  └──────▲───────┘         │
│         │                 │                 │                  │
│         └────────────────┬┴─────────────────┘                  │
│                          │                                     │
│                    ┌─────▼─────┐                               │
│                    │ Dashboard │                               │
│                    └─────┬─────┘                               │
└──────────────────────────┼─────────────────────────────────────┘
                           │ HTTP/REST
┌──────────────────────────┼─────────────────────────────────────┐
│                     FLASK API                                  │
│                          │                                     │
│  ┌───────────────────────▼────────────────────────────┐       │
│  │                  /api/process                       │       │
│  └───────────────────────┬────────────────────────────┘       │
│                          │                                     │
│  ┌───────────┐    ┌──────▼──────┐    ┌────────────┐           │
│  │  Whisper  │◀───│   Audio     │    │  Classifier │           │
│  │    STT    │───▶│  Processor  │───▶│   + Router  │           │
│  └───────────┘    └─────────────┘    └──────┬─────┘           │
│                                              │                 │
│  ┌───────────────────────────────────────────▼────────┐       │
│  │                    Database (SQLite)                │       │
│  └────────────────────────────────────────────────────┘       │
└────────────────────────────────────────────────────────────────┘
```

---

## ❓ Troubleshooting

### "Whisper model not found"

```bash
pip install openai-whisper
# First run downloads model (~140MB for 'base')
```

### "No module named 'librosa'"

```bash
pip install librosa soundfile
```

### "FFmpeg not found"

- **Windows**: Download from https://ffmpeg.org/download.html and add to PATH
- **Linux**: `sudo apt install ffmpeg`
- **Mac**: `brew install ffmpeg`

### "Permission denied for microphone"

- Allow microphone access in browser settings
- Use HTTPS in production for secure context

### "Database locked"

```bash
# Delete and reinitialize
del rapid100.db
python database.py
```

### Slow Whisper transcription

Edit `config.py`:
```python
WHISPER_MODEL = "tiny"  # Faster but less accurate
```

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Category Classification Accuracy | ~92% |
| Severity Classification Accuracy | ~85% |
| Average Processing Time (text) | <100ms |
| Average Processing Time (audio) | 2-5s |
| Supported Audio Duration | Up to 3 min |

---

## 🎓 Hackathon Demo Tips

1. **Pre-load models**: Run server once before demo to cache Whisper model
2. **Use text input**: Faster for live demos than audio
3. **Prepare test cases**: Have diverse emergency scenarios ready
4. **Show statistics**: Demonstrate real-time analytics
5. **Tamil phrases**: Show multilingual support with Tamil inputs

---

## 📜 License

MIT License - Free for educational and hackathon use.

---

## 🙏 Acknowledgments

- OpenAI Whisper for speech recognition
- Scikit-learn for ML classification
- Flask for the web framework

---

<div align="center">

**Built for emergency response optimization** 🚨

*RAPID-100 - Because every second counts*

</div>
