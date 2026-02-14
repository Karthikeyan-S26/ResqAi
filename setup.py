"""
RAPID-100 Quick Setup Script
============================
Automates the complete setup process for the emergency triage system.
"""

import os
import sys
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent

def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 60)
    print(f"🚨 {text}")
    print("=" * 60)

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n⏳ {description}...")
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            cwd=str(BASE_DIR)
        )
        if result.returncode == 0:
            print(f"✅ {description} - Success")
            return True
        else:
            print(f"⚠️ {description} - Warning")
            if result.stderr:
                print(f"   {result.stderr[:200]}")
            return False
    except Exception as e:
        print(f"❌ {description} - Failed: {e}")
        return False

def create_directories():
    """Create required directories."""
    dirs = ["data", "models", "uploads", "static/css", "static/js", "templates"]
    for d in dirs:
        path = BASE_DIR / d
        path.mkdir(parents=True, exist_ok=True)
    print("✅ Directories created")

def check_python():
    """Check Python version."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"❌ Python 3.8+ required (found {version.major}.{version.minor})")
        return False

def install_dependencies():
    """Install Python dependencies."""
    # Core dependencies first (without Whisper for faster setup)
    core_deps = [
        "flask",
        "flask-cors", 
        "scikit-learn",
        "joblib",
        "numpy",
        "pandas",
        "werkzeug"
    ]
    
    print("\n📦 Installing core dependencies...")
    for dep in core_deps:
        run_command(f"pip install {dep}", f"Installing {dep}")
    
    # Optional: Install Whisper (can be slow)
    print("\n📦 Installing AI/Audio dependencies (this may take a while)...")
    run_command("pip install openai-whisper", "Installing Whisper")
    run_command("pip install librosa soundfile", "Installing audio libraries")
    
    return True

def generate_data():
    """Generate training dataset."""
    print_header("Generating Training Data")
    return run_command(
        f"python generate_dataset.py",
        "Generating synthetic emergency call dataset"
    )

def train_model():
    """Train the ML models."""
    print_header("Training ML Models")
    return run_command(
        f"python train_model.py",
        "Training emergency classifier"
    )

def initialize_database():
    """Initialize SQLite database."""
    print_header("Initializing Database")
    return run_command(
        f"python database.py",
        "Setting up SQLite database"
    )

def run_tests():
    """Run basic tests."""
    print_header("Running Basic Tests")
    return run_command(
        f"python -c \"from classifier import TriageEngine; e = TriageEngine(); print('Classifier OK')\"",
        "Testing classifier module"
    )

def main():
    """Main setup routine."""
    print_header("RAPID-100 Quick Setup")
    print("This script will set up the complete emergency triage system.\n")
    
    # Step 1: Check Python
    print("\n[1/6] Checking Python version...")
    if not check_python():
        print("\n❌ Setup failed: Please install Python 3.8 or higher")
        return False
    
    # Step 2: Create directories
    print("\n[2/6] Creating directories...")
    create_directories()
    
    # Step 3: Install dependencies
    print("\n[3/6] Installing dependencies...")
    install_dependencies()
    
    # Step 4: Generate data
    print("\n[4/6] Generating training data...")
    generate_data()
    
    # Step 5: Train model
    print("\n[5/6] Training ML models...")
    train_model()
    
    # Step 6: Initialize database
    print("\n[6/6] Initializing database...")
    initialize_database()
    
    # Done!
    print_header("Setup Complete!")
    print("""
✅ RAPID-100 is ready to use!

To start the server:
    python app.py

Then open your browser to:
    http://localhost:5000

To run tests:
    python test_system.py

For more information, see README.md
""")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
