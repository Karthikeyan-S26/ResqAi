"""
RAPID-100 Flask Backend API
============================
REST API for the emergency call triage system.
Handles audio upload, transcription, classification, and routing.
"""

import sys
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Add local lib folder to path for Whisper
lib_path = Path(__file__).parent / "lib"
if lib_path.exists():
    sys.path.insert(0, str(lib_path))

import os
import json
import tempfile
from pathlib import Path
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, render_template
from flask_cors import CORS
from werkzeug.utils import secure_filename
import logging

# Import RAPID-100 modules
from audio_processor import EmergencyCallProcessor, process_text_input
from classifier import TriageEngine
from database import DatabaseManager
from call_center import (
    CallCenterController, EMERGENCY_NUMBER, 
    CallerProfile, EmergencyCall
)

# Try to import Twilio integration
try:
    from twilio_integration import register_twilio_routes, TWILIO_AVAILABLE
except ImportError:
    TWILIO_AVAILABLE = False
    register_twilio_routes = None

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# FLASK APP CONFIGURATION
# ============================================================================

app = Flask(__name__, 
            static_folder='static',
            template_folder='templates')
CORS(app)  # Enable CORS for frontend

# Configuration
BASE_DIR = Path(__file__).parent
UPLOAD_FOLDER = BASE_DIR / 'uploads'
UPLOAD_FOLDER.mkdir(exist_ok=True)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['JSON_SORT_KEYS'] = False  # Preserve key order in responses

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'webm', 'wma'}

# ============================================================================
# PERFORMANCE: Simple stats cache
# ============================================================================
_stats_cache = {
    'data': None,
    'timestamp': 0,
    'ttl': 5  # Cache for 5 seconds
}

def get_cached_stats():
    """Get statistics with caching for performance."""
    import time
    current_time = time.time()
    
    if (_stats_cache['data'] is None or 
        current_time - _stats_cache['timestamp'] > _stats_cache['ttl']):
        _stats_cache['data'] = db.get_statistics()
        _stats_cache['timestamp'] = current_time
    
    return _stats_cache['data']

# ============================================================================
# INITIALIZE COMPONENTS
# ============================================================================

# Initialize triage engine
triage_engine = TriageEngine()
logger.info("✅ Triage engine initialized")

# Initialize database
db = DatabaseManager()
logger.info("✅ Database initialized")

# Initialize call center controller
call_center = CallCenterController(triage_engine)
logger.info(f"✅ Call center initialized (Emergency: {EMERGENCY_NUMBER})")

# Audio processor (lazy loaded to save memory)
audio_processor = None

def get_audio_processor():
    """Lazy load audio processor."""
    global audio_processor
    if audio_processor is None:
        try:
            audio_processor = EmergencyCallProcessor(whisper_model="base")
            logger.info("✅ Audio processor initialized")
        except Exception as e:
            logger.error(f"Failed to initialize audio processor: {e}")
            return None
    return audio_processor

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============================================================================
# API ROUTES
# ============================================================================

@app.route('/')
def index():
    """Serve the main dashboard."""
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "RAPID-100",
        "timestamp": datetime.now().isoformat(),
        "version": "1.0.0"
    })

# ============================================================================
# AUDIO PROCESSING ENDPOINTS
# ============================================================================

@app.route('/api/process/audio', methods=['POST'])
def process_audio():
    """
    Process uploaded audio file.
    
    Expects: multipart/form-data with 'audio' file
    Returns: Triage result with classification and routing
    """
    logger.info("📞 Received audio processing request")
    
    # Check if audio file is present
    if 'audio' not in request.files:
        return jsonify({
            "success": False,
            "error": "No audio file provided"
        }), 400
    
    file = request.files['audio']
    
    if file.filename == '':
        return jsonify({
            "success": False,
            "error": "No file selected"
        }), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": f"File type not allowed. Supported: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)
        logger.info(f"📁 Saved audio file: {saved_filename}")
        
        # Get audio processor
        processor = get_audio_processor()
        if processor is None:
            # Fallback: Can't process audio, return error with suggestion
            return jsonify({
                "success": False,
                "error": "Audio processor not available. Please use text input instead.",
                "suggestion": "Use /api/process/text endpoint with emergency text"
            }), 503
        
        # Process audio (transcribe)
        transcription_result = processor.process_audio(filepath)
        
        if not transcription_result.get("success"):
            return jsonify({
                "success": False,
                "error": transcription_result.get("error", "Transcription failed")
            }), 500
        
        transcript = transcription_result.get("text", "")
        
        if not transcript:
            return jsonify({
                "success": False,
                "error": "Could not transcribe audio. Please try again or use text input."
            }), 400
        
        # Classify and route
        triage_result = triage_engine.process(transcript)
        
        # Add audio metadata
        triage_result["audio_filename"] = saved_filename
        triage_result["audio_duration"] = transcription_result.get("duration", 0)
        triage_result["language"] = transcription_result.get("language", "unknown")
        triage_result["transcription"] = transcript
        
        # Save to database
        db.save_call(triage_result)
        logger.info(f"✅ Processed call: {triage_result['triage_id']}")
        
        return jsonify({
            "success": True,
            "result": triage_result
        })
        
    except Exception as e:
        logger.error(f"Error processing audio: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/process/text', methods=['POST'])
def process_text():
    """
    Process text input directly (for testing without audio).
    
    Expects: JSON with 'text' field
    Returns: Triage result with classification and routing
    """
    logger.info("📝 Received text processing request")
    
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({
            "success": False,
            "error": "No text provided. Send JSON with 'text' field."
        }), 400
    
    text = data['text'].strip()
    
    if not text:
        return jsonify({
            "success": False,
            "error": "Empty text provided"
        }), 400
    
    if len(text) < 5:
        return jsonify({
            "success": False,
            "error": "Text too short. Please provide more details about the emergency."
        }), 400
    
    try:
        # Classify and route
        triage_result = triage_engine.process(text)
        
        # Add metadata
        triage_result["input_type"] = "text"
        triage_result["transcription"] = text
        
        # Save to database
        db.save_call(triage_result)
        logger.info(f"✅ Processed text call: {triage_result['triage_id']}")
        
        return jsonify({
            "success": True,
            "result": triage_result
        })
        
    except Exception as e:
        logger.error(f"Error processing text: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ============================================================================
# CALL MANAGEMENT ENDPOINTS
# ============================================================================

@app.route('/api/calls', methods=['GET'])
def get_calls():
    """
    Get emergency calls with optional filtering.
    
    Query params:
        - limit: Number of records (default: 50)
        - status: Filter by status (new, dispatched, resolved)
        - severity: Minimum severity level
    """
    try:
        limit = request.args.get('limit', 50, type=int)
        status = request.args.get('status', None)
        min_severity = request.args.get('severity', None, type=int)
        
        if status:
            calls = db.get_calls_by_status(status)
        elif min_severity:
            calls = db.get_calls_by_severity(min_severity)
        else:
            calls = db.get_recent_calls(limit)
        
        # Parse JSON fields
        for call in calls:
            if call.get('all_departments'):
                call['all_departments'] = json.loads(call['all_departments'])
            if call.get('full_result'):
                call['full_result'] = json.loads(call['full_result'])
        
        return jsonify({
            "success": True,
            "count": len(calls),
            "calls": calls
        })
        
    except Exception as e:
        logger.error(f"Error fetching calls: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/calls/<triage_id>', methods=['GET'])
def get_call(triage_id: str):
    """Get a specific call by triage ID."""
    try:
        call = db.get_call(triage_id)
        
        if not call:
            return jsonify({
                "success": False,
                "error": "Call not found"
            }), 404
        
        # Parse JSON fields
        if call.get('all_departments'):
            call['all_departments'] = json.loads(call['all_departments'])
        if call.get('full_result'):
            call['full_result'] = json.loads(call['full_result'])
        
        return jsonify({
            "success": True,
            "call": call
        })
        
    except Exception as e:
        logger.error(f"Error fetching call: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/calls/<triage_id>/status', methods=['PUT'])
def update_call_status(triage_id: str):
    """
    Update call status.
    
    Expects: JSON with 'status' and optional 'notes'
    """
    try:
        data = request.get_json()
        
        if not data or 'status' not in data:
            return jsonify({
                "success": False,
                "error": "Status not provided"
            }), 400
        
        valid_statuses = ['new', 'dispatched', 'resolved', 'cancelled']
        status = data['status']
        
        if status not in valid_statuses:
            return jsonify({
                "success": False,
                "error": f"Invalid status. Must be one of: {', '.join(valid_statuses)}"
            }), 400
        
        notes = data.get('notes', '')
        
        success = db.update_status(triage_id, status, notes)
        
        if success:
            logger.info(f"📋 Updated status for {triage_id}: {status}")
            return jsonify({
                "success": True,
                "message": f"Status updated to {status}"
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to update status"
            }), 500
            
    except Exception as e:
        logger.error(f"Error updating status: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ============================================================================
# STATISTICS ENDPOINT
# ============================================================================

@app.route('/api/stats', methods=['GET'])
def get_statistics_endpoint():
    """Get system statistics (cached for performance)."""
    try:
        stats = get_cached_stats()
        
        return jsonify({
            "success": True,
            "statistics": stats
        })
        
    except Exception as e:
        logger.error(f"Error fetching statistics: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ============================================================================
# CLASSIFICATION PREVIEW (No DB save)
# ============================================================================

@app.route('/api/classify/preview', methods=['POST'])
def classify_preview():
    """
    Preview classification without saving to database.
    Useful for testing and demos.
    """
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({
            "success": False,
            "error": "No text provided"
        }), 400
    
    text = data['text'].strip()
    
    if not text:
        return jsonify({
            "success": False,
            "error": "Empty text provided"
        }), 400
    
    try:
        triage_result = triage_engine.process(text)
        
        return jsonify({
            "success": True,
            "preview": True,
            "result": triage_result
        })
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ============================================================================
# COMMAND CENTER API ENDPOINTS
# ============================================================================

@app.route('/command-center')
def command_center():
    """Serve the command center dashboard."""
    return render_template('command_center.html')

@app.route('/api/emergency-number', methods=['GET'])
def get_emergency_number():
    """Get the central emergency intake number."""
    return jsonify({
        "success": True,
        "emergency_number": EMERGENCY_NUMBER,
        "formatted": f"+91 {EMERGENCY_NUMBER[:5]} {EMERGENCY_NUMBER[5:]}"
    })

@app.route('/api/call-center/intake', methods=['POST'])
def call_intake():
    """
    Process incoming emergency call to 8939533725.
    Handles both audio and text inputs.
    """
    logger.info(f"📞 Incoming call to {EMERGENCY_NUMBER}")
    
    data = request.get_json() if request.is_json else {}
    
    # Get transcript (from text input or prior transcription)
    transcript = data.get('transcript', data.get('text', ''))
    caller_number = data.get('caller_number')
    
    if not transcript:
        return jsonify({
            "success": False,
            "error": "No transcript provided"
        }), 400
    
    try:
        # Process through call center
        result = call_center.process_incoming_call(
            transcript=transcript,
            caller_number=caller_number
        )
        
        logger.info(f"✅ Call processed: {result['call']['call_id']}")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error processing call: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/intake/audio', methods=['POST'])
def call_intake_audio():
    """
    Process incoming audio call to 8939533725.
    Transcribes audio and processes through call center.
    """
    logger.info(f"📞🎤 Incoming audio call to {EMERGENCY_NUMBER}")
    
    if 'audio' not in request.files:
        return jsonify({
            "success": False,
            "error": "No audio file provided"
        }), 400
    
    file = request.files['audio']
    caller_number = request.form.get('caller_number')
    
    try:
        # Save and transcribe
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)
        file.save(filepath)
        
        # Get audio processor
        processor = get_audio_processor()
        if processor is None:
            return jsonify({
                "success": False,
                "error": "Audio processor not available"
            }), 503
        
        # Transcribe
        transcription_result = processor.process_audio(filepath)
        transcript = transcription_result.get("text", "")
        
        if not transcript:
            return jsonify({
                "success": False,
                "error": "Could not transcribe audio"
            }), 400
        
        # Process through call center
        result = call_center.process_incoming_call(
            transcript=transcript,
            caller_number=caller_number
        )
        
        # Add audio metadata
        result['audio_filename'] = saved_filename
        result['audio_duration'] = transcription_result.get("duration", 0)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error processing audio call: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/queue', methods=['GET'])
def get_priority_queue():
    """Get the priority-sorted call queue."""
    try:
        limit = request.args.get('limit', 50, type=int)
        queue = call_center.queue_manager.get_queue(limit)
        
        return jsonify({
            "success": True,
            "emergency_number": EMERGENCY_NUMBER,
            "count": len(queue),
            "queue": queue
        })
        
    except Exception as e:
        logger.error(f"Error fetching queue: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/dashboard', methods=['GET'])
def get_dashboard_data():
    """Get full command center dashboard data."""
    try:
        dashboard = call_center.get_dashboard_data()
        
        return jsonify({
            "success": True,
            **dashboard
        })
        
    except Exception as e:
        logger.error(f"Error fetching dashboard: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/stats', methods=['GET'])
def get_call_center_stats():
    """Get call center statistics."""
    try:
        stats = call_center.db.get_queue_stats()
        
        return jsonify({
            "success": True,
            "emergency_number": EMERGENCY_NUMBER,
            "statistics": stats
        })
        
    except Exception as e:
        logger.error(f"Error fetching stats: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/call/<call_id>', methods=['GET'])
def get_call_details(call_id: str):
    """Get full details of a specific call."""
    try:
        call = call_center.get_call_details(call_id)
        
        if not call:
            return jsonify({
                "success": False,
                "error": "Call not found"
            }), 404
        
        return jsonify({
            "success": True,
            "call": call
        })
        
    except Exception as e:
        logger.error(f"Error fetching call: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/call/<call_id>/status', methods=['PUT'])
def update_queue_call_status(call_id: str):
    """Update call status in queue."""
    try:
        data = request.get_json()
        status = data.get('status')
        
        if not status:
            return jsonify({
                "success": False,
                "error": "Status not provided"
            }), 400
        
        valid_statuses = ['queued', 'ai_handling', 'dispatcher_handling', 
                          'dispatched', 'resolved', 'cancelled']
        
        if status not in valid_statuses:
            return jsonify({
                "success": False,
                "error": f"Invalid status. Must be one of: {', '.join(valid_statuses)}"
            }), 400
        
        success = call_center.queue_manager.update_status(call_id, status)
        
        if success:
            return jsonify({
                "success": True,
                "message": f"Status updated to {status}"
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to update status"
            }), 500
            
    except Exception as e:
        logger.error(f"Error updating status: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/caller/<phone_number>', methods=['GET'])
def get_caller_info(phone_number: str):
    """Get caller profile information."""
    try:
        profile = call_center.get_caller_profile(phone_number)
        
        if not profile:
            return jsonify({
                "success": True,
                "profile": None,
                "message": "Unknown caller"
            })
        
        return jsonify({
            "success": True,
            "profile": profile
        })
        
    except Exception as e:
        logger.error(f"Error fetching caller: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/callers', methods=['GET'])
def get_all_callers():
    """Get all registered caller profiles."""
    try:
        callers = call_center.db.get_all_callers()
        
        return jsonify({
            "success": True,
            "count": len(callers),
            "callers": callers
        })
        
    except Exception as e:
        logger.error(f"Error fetching callers: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/caller', methods=['POST'])
def create_caller_profile():
    """Create or update caller profile."""
    try:
        data = request.get_json()
        
        if not data or 'phone_number' not in data:
            return jsonify({
                "success": False,
                "error": "Phone number required"
            }), 400
        
        profile = CallerProfile(
            phone_number=data['phone_number'],
            name=data.get('name', 'Unknown Caller'),
            area=data.get('area', 'Unknown'),
            latitude=data.get('latitude', 0.0),
            longitude=data.get('longitude', 0.0)
        )
        
        success = call_center.db.create_or_update_caller(profile)
        
        if success:
            return jsonify({
                "success": True,
                "message": "Caller profile saved"
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to save profile"
            }), 500
            
    except Exception as e:
        logger.error(f"Error saving caller: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/history', methods=['GET'])
def get_call_history():
    """Get call history."""
    try:
        limit = request.args.get('limit', 100, type=int)
        history = call_center.db.get_call_history(limit)
        
        return jsonify({
            "success": True,
            "count": len(history),
            "history": history
        })
        
    except Exception as e:
        logger.error(f"Error fetching history: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/call-center/simulate', methods=['POST'])
def simulate_emergency_call():
    """
    Simulate an incoming emergency call for testing.
    Generates random caller if not specified.
    """
    try:
        data = request.get_json() or {}
        
        # Sample emergency scenarios for simulation
        scenarios = [
            "There's been a severe accident on MG Road! A bus hit multiple vehicles, people are trapped!",
            "My mother collapsed! She's diabetic and not responding, please send ambulance!",
            "Fire in the apartment complex at 4th cross street! Smoke everywhere, children stuck on 5th floor!",
            "Armed robbery in progress at State Bank! They have hostages!",
            "Building collapse near central market! Construction site, workers buried!",
            "Heart attack! My husband is clutching his chest and turning blue!",
            "Gas leak in residential area! Strong smell, people evacuating!",
            "Multiple vehicle pile-up on highway! Tanker involved, fuel spilling!"
        ]
        
        import random
        transcript = data.get('transcript', random.choice(scenarios))
        caller_number = data.get('caller_number')
        
        result = call_center.process_incoming_call(
            transcript=transcript,
            caller_number=caller_number
        )
        
        return jsonify({
            "success": True,
            "simulated": True,
            **result
        })
        
    except Exception as e:
        logger.error(f"Error simulating call: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found"
    }), 404

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "File too large. Maximum size is 50MB."
    }), 413

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "success": False,
        "error": "Internal server error"
    }), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    # Ensure UTF-8 output
    import sys
    import io
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    
    print("[RAPID-100] Emergency Triage System")
    print("=" * 50)
    print("[SERVER] Starting Flask server...")
    print(f"[FOLDER] Upload folder: {UPLOAD_FOLDER}")
    
    # Register Twilio routes if available
    if register_twilio_routes and TWILIO_AVAILABLE:
        twilio_handler = register_twilio_routes(app, call_center)
        print(f"[PHONE] Twilio integration enabled: {EMERGENCY_NUMBER}")
        print("   Configure webhooks in Twilio Console:")
        print("   - Voice URL: https://your-domain/twilio/voice")
        print("   - Status URL: https://your-domain/twilio/status")
    else:
        print("[PHONE] Twilio integration: Not configured (using web recording only)")
        print("   To enable phone calls, install twilio: pip install twilio")
        print("   Set TWILIO_ACCOUNT_SID and TWILIO_AUTH_TOKEN env variables")
    
    print("=" * 50)
    
    # Run the server
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True,
        threaded=True
    )
