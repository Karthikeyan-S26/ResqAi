"""
RAPID-100 Configuration File
============================
Central configuration for the emergency triage system.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).parent.absolute()
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Create directories if they don't exist
for dir_path in [DATA_DIR, MODELS_DIR, UPLOADS_DIR, STATIC_DIR, TEMPLATES_DIR]:
    dir_path.mkdir(exist_ok=True)

# Database Configuration
DATABASE_PATH = BASE_DIR / "rapid100.db"

# Whisper Model Configuration
WHISPER_MODEL = "base"  # Options: tiny, base, small, medium, large
# Use "tiny" for faster processing, "base" for better accuracy

# Audio Configuration
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm'}
MAX_AUDIO_LENGTH_SECONDS = 120  # Maximum 2 minutes for demo

# Emergency Categories
EMERGENCY_CATEGORIES = ["accident", "medical", "fire", "crime"]

# Department Routing Map
DEPARTMENT_ROUTING = {
    "accident": ["ambulance"],
    "medical": ["ambulance"],
    "fire": ["fire_department"],
    "crime": ["police"],
    "critical": ["ambulance", "fire_department", "police"]  # Multiple services
}

# Severity Levels (1 = Low, 5 = Critical)
SEVERITY_LEVELS = {
    1: "Low",
    2: "Moderate", 
    3: "High",
    4: "Severe",
    5: "Critical"
}

# Critical Keywords for Severity Detection (English + Tamil transliterations)
SEVERITY_KEYWORDS = {
    5: [  # Critical
        "dying", "dead", "unconscious", "not breathing", "heart attack",
        "massive", "explosion", "collapsed", "shooting", "stabbed",
        "trapped", "drowning", "severe bleeding", "gunshot",
        # Tamil words (transliterated)
        "saavu", "seththu", "maranam", "irantha", "udal"
    ],
    4: [  # Severe
        "bleeding", "broken", "severe", "emergency", "urgent", "burning",
        "spreading", "multiple", "serious", "critical", "intensive",
        # Tamil
        "periya", "mosam", "avasaram", "theekkaayam"
    ],
    3: [  # High
        "injured", "hurt", "pain", "smoke", "flames", "assault",
        "robbery", "theft", "crash", "collision", "fight",
        # Tamil
        "vali", "kaayam", "thee", "adichu", "ottu"
    ],
    2: [  # Moderate
        "minor", "small", "slight", "suspicious", "concern", "worried",
        # Tamil  
        "konjam", "sirithu", "sandegam"
    ],
    1: [  # Low
        "noise", "disturbance", "complaint", "inquiry", "question",
        # Tamil
        "saththa", "prachanai"
    ]
}

# Emergency Type Keywords (English + Tamil)
EMERGENCY_KEYWORDS = {
    "accident": [
        "accident", "crash", "collision", "hit", "vehicle", "car", "bike",
        "bus", "truck", "road", "highway", "overturned", "rollover",
        # Tamil
        "vidapadha", "ottu", "vandi", "car", "bus", "lorry", "saalai"
    ],
    "medical": [
        "heart", "breathing", "pain", "chest", "stroke", "seizure",
        "diabetic", "pregnant", "labor", "fever", "unconscious", "fainted",
        "choking", "allergic", "overdose", "poison", "vomiting", "bleeding",
        # Tamil
        "idhayam", "vali", "kaichal", "mayangi", "ratham", "vanthi",
        "moochu", "prasavam", "sugar"
    ],
    "fire": [
        "fire", "burning", "flames", "smoke", "explosion", "gas leak",
        "electrical", "short circuit", "spreading", "trapped in fire",
        # Tamil
        "thee", "puhai", "vedikkai", "gas", "current", "keezhe"
    ],
    "crime": [
        "robbery", "theft", "stolen", "attack", "assault", "fight",
        "burglar", "intruder", "weapon", "gun", "knife", "threatening",
        "suspicious", "break in", "murder", "kidnap", "domestic violence",
        # Tamil
        "thirudan", "adichaan", "kolai", "thallal", "kai", "kaththi",
        "thuppaakki", "bayam", "manushanai"
    ]
}

# Flask Configuration
FLASK_DEBUG = True
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
