"""
RAPID-100 Call Center Module
=============================
Handles call intake, priority queue, and dispatcher management.
Emergency Number: 8939533725
"""

import sqlite3
import json
import random
import threading
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field, asdict
from enum import Enum
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# CONSTANTS
# ============================================================================

EMERGENCY_NUMBER = "8939533725"
DATABASE_PATH = Path(__file__).parent / "rapid100.db"

# Severity levels
class Severity(Enum):
    CRITICAL = 5
    SEVERE = 4
    MEDIUM = 3
    LOW = 2
    MINIMAL = 1

# Call status
class CallStatus(Enum):
    QUEUED = "queued"
    AI_HANDLING = "ai_handling"
    DISPATCHER_HANDLING = "dispatcher_handling"
    DISPATCHED = "dispatched"
    RESOLVED = "resolved"
    CANCELLED = "cancelled"

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class CallerProfile:
    """Caller profile information."""
    phone_number: str
    name: str = "Unknown Caller"
    area: str = "Unknown"
    latitude: float = 0.0
    longitude: float = 0.0
    previous_calls: int = 0
    
@dataclass
class EmergencyCall:
    """Emergency call record."""
    call_id: str
    caller_number: str
    emergency_number: str = EMERGENCY_NUMBER
    transcript: str = ""
    emergency_type: str = ""
    severity: int = 3
    severity_label: str = "Medium"
    timestamp: str = ""
    status: str = "queued"
    ai_handled: bool = False
    dispatcher_id: Optional[str] = None
    caller_profile: Optional[Dict] = None
    triage_result: Optional[Dict] = None
    dispatch_actions: List[Dict] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    @property
    def priority_score(self) -> int:
        """Calculate priority score for queue ordering."""
        # Higher severity = higher priority
        # Older calls get slight boost
        base_score = self.severity * 100
        
        # Time factor (older calls get priority boost)
        try:
            call_time = datetime.fromisoformat(self.timestamp)
            age_seconds = (datetime.now() - call_time).total_seconds()
            time_boost = min(age_seconds / 60, 20)  # Max 20 point boost
        except:
            time_boost = 0
            
        return int(base_score + time_boost)

# ============================================================================
# DATABASE SCHEMA EXTENSIONS
# ============================================================================

CALL_CENTER_SCHEMA = """
-- Caller Profiles Table
CREATE TABLE IF NOT EXISTS caller_profiles (
    phone_number TEXT PRIMARY KEY,
    name TEXT DEFAULT 'Unknown Caller',
    area TEXT DEFAULT 'Unknown',
    latitude REAL DEFAULT 0.0,
    longitude REAL DEFAULT 0.0,
    address TEXT,
    emergency_contact TEXT,
    medical_notes TEXT,
    previous_calls INTEGER DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Priority Call Queue Table
CREATE TABLE IF NOT EXISTS call_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    call_id TEXT UNIQUE NOT NULL,
    caller_number TEXT NOT NULL,
    emergency_number TEXT DEFAULT '8939533725',
    transcript TEXT,
    emergency_type TEXT,
    severity INTEGER DEFAULT 3,
    severity_label TEXT DEFAULT 'Medium',
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'queued',
    ai_handled INTEGER DEFAULT 0,
    dispatcher_id TEXT,
    caller_profile TEXT,  -- JSON
    triage_result TEXT,   -- JSON
    dispatch_actions TEXT, -- JSON array
    priority_score INTEGER DEFAULT 0,
    queue_position INTEGER DEFAULT 0,
    FOREIGN KEY (caller_number) REFERENCES caller_profiles(phone_number)
);

-- Dispatch Logs Table
CREATE TABLE IF NOT EXISTS dispatch_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dispatch_id TEXT UNIQUE NOT NULL,
    call_id TEXT NOT NULL,
    department TEXT NOT NULL,
    action TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    status TEXT DEFAULT 'pending',
    response_time TEXT,
    notes TEXT,
    FOREIGN KEY (call_id) REFERENCES call_queue(call_id)
);

-- Dispatcher Status Table
CREATE TABLE IF NOT EXISTS dispatchers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dispatcher_id TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    status TEXT DEFAULT 'available',  -- available, busy, offline
    current_call_id TEXT,
    calls_handled INTEGER DEFAULT 0,
    last_active DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_queue_severity ON call_queue(severity DESC);
CREATE INDEX IF NOT EXISTS idx_queue_status ON call_queue(status);
CREATE INDEX IF NOT EXISTS idx_queue_priority ON call_queue(priority_score DESC);
CREATE INDEX IF NOT EXISTS idx_dispatch_call ON dispatch_logs(call_id);
CREATE INDEX IF NOT EXISTS idx_caller_phone ON caller_profiles(phone_number);
"""

# ============================================================================
# CALL CENTER DATABASE MANAGER
# ============================================================================

class CallCenterDB:
    """Database manager for call center operations."""
    
    def __init__(self, db_path: str = None):
        self.db_path = Path(db_path) if db_path else DATABASE_PATH
        self._init_schema()
        self._seed_sample_data()
    
    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_schema(self):
        """Initialize call center schema."""
        try:
            with self._get_connection() as conn:
                conn.executescript(CALL_CENTER_SCHEMA)
                conn.commit()
            logger.info("✅ Call center schema initialized")
        except Exception as e:
            logger.error(f"Schema initialization error: {e}")
    
    def _seed_sample_data(self):
        """Seed sample caller profiles for demo."""
        sample_callers = [
            ("9876543210", "Rajesh Kumar", "Anna Nagar", 13.0850, 80.2101),
            ("9876543211", "Priya Sharma", "T. Nagar", 13.0418, 80.2341),
            ("9876543212", "Mohammed Ali", "Velachery", 12.9815, 80.2180),
            ("9876543213", "Lakshmi Devi", "Adyar", 13.0012, 80.2565),
            ("9876543214", "Suresh Rajan", "Mylapore", 13.0368, 80.2676),
            ("9876543215", "Kavitha M", "Kodambakkam", 13.0524, 80.2252),
            ("9876543216", "Arun Prakash", "Guindy", 13.0067, 80.2206),
            ("9876543217", "Meena S", "Porur", 13.0358, 80.1564),
            ("9876543218", "Vijay K", "Tambaram", 12.9249, 80.1000),
            ("9876543219", "Divya R", "Perambur", 13.1187, 80.2333),
        ]
        
        try:
            with self._get_connection() as conn:
                for phone, name, area, lat, lon in sample_callers:
                    conn.execute("""
                        INSERT OR IGNORE INTO caller_profiles 
                        (phone_number, name, area, latitude, longitude)
                        VALUES (?, ?, ?, ?, ?)
                    """, (phone, name, area, lat, lon))
                conn.commit()
        except Exception as e:
            logger.warning(f"Sample data seeding: {e}")
    
    # -------------------------------------------------------------------------
    # Caller Profile Operations
    # -------------------------------------------------------------------------
    
    def get_caller_profile(self, phone_number: str) -> Optional[CallerProfile]:
        """Get caller profile by phone number."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM caller_profiles WHERE phone_number = ?",
                (phone_number,)
            ).fetchone()
            
            if row:
                return CallerProfile(
                    phone_number=row["phone_number"],
                    name=row["name"],
                    area=row["area"],
                    latitude=row["latitude"],
                    longitude=row["longitude"],
                    previous_calls=row["previous_calls"]
                )
        return None
    
    def create_or_update_caller(self, profile: CallerProfile) -> bool:
        """Create or update caller profile."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO caller_profiles (phone_number, name, area, latitude, longitude)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(phone_number) DO UPDATE SET
                        name = excluded.name,
                        area = excluded.area,
                        latitude = excluded.latitude,
                        longitude = excluded.longitude,
                        updated_at = CURRENT_TIMESTAMP
                """, (profile.phone_number, profile.name, profile.area, 
                      profile.latitude, profile.longitude))
                conn.commit()
            return True
        except Exception as e:
            logger.error(f"Error saving caller profile: {e}")
            return False
    
    def increment_caller_calls(self, phone_number: str):
        """Increment call count for caller."""
        with self._get_connection() as conn:
            conn.execute("""
                UPDATE caller_profiles 
                SET previous_calls = previous_calls + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE phone_number = ?
            """, (phone_number,))
            conn.commit()
    
    def get_all_callers(self) -> List[Dict]:
        """Get all caller profiles."""
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM caller_profiles ORDER BY name").fetchall()
            return [dict(row) for row in rows]
    
    # -------------------------------------------------------------------------
    # Call Queue Operations
    # -------------------------------------------------------------------------
    
    def add_to_queue(self, call: EmergencyCall) -> bool:
        """Add call to priority queue."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO call_queue (
                        call_id, caller_number, emergency_number, transcript,
                        emergency_type, severity, severity_label, timestamp,
                        status, ai_handled, dispatcher_id, caller_profile,
                        triage_result, dispatch_actions, priority_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    call.call_id, call.caller_number, call.emergency_number,
                    call.transcript, call.emergency_type, call.severity,
                    call.severity_label, call.timestamp, call.status,
                    1 if call.ai_handled else 0, call.dispatcher_id,
                    json.dumps(call.caller_profile) if call.caller_profile else None,
                    json.dumps(call.triage_result) if call.triage_result else None,
                    json.dumps(call.dispatch_actions),
                    call.priority_score
                ))
                conn.commit()
                
                # Increment caller's call count
                self.increment_caller_calls(call.caller_number)
                
            return True
        except Exception as e:
            logger.error(f"Error adding to queue: {e}")
            return False
    
    def get_priority_queue(self, limit: int = 50) -> List[Dict]:
        """Get calls sorted by priority (highest first)."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM call_queue 
                WHERE status IN ('queued', 'ai_handling', 'dispatcher_handling')
                ORDER BY severity DESC, priority_score DESC, timestamp ASC
                LIMIT ?
            """, (limit,)).fetchall()
            
            calls = []
            for row in rows:
                call_dict = dict(row)
                # Parse JSON fields
                if call_dict.get('caller_profile'):
                    call_dict['caller_profile'] = json.loads(call_dict['caller_profile'])
                if call_dict.get('triage_result'):
                    call_dict['triage_result'] = json.loads(call_dict['triage_result'])
                if call_dict.get('dispatch_actions'):
                    call_dict['dispatch_actions'] = json.loads(call_dict['dispatch_actions'])
                calls.append(call_dict)
            
            return calls
    
    def get_call(self, call_id: str) -> Optional[Dict]:
        """Get specific call by ID."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM call_queue WHERE call_id = ?",
                (call_id,)
            ).fetchone()
            
            if row:
                call_dict = dict(row)
                if call_dict.get('caller_profile'):
                    call_dict['caller_profile'] = json.loads(call_dict['caller_profile'])
                if call_dict.get('triage_result'):
                    call_dict['triage_result'] = json.loads(call_dict['triage_result'])
                if call_dict.get('dispatch_actions'):
                    call_dict['dispatch_actions'] = json.loads(call_dict['dispatch_actions'])
                return call_dict
        return None
    
    def update_call_status(self, call_id: str, status: str, 
                           dispatcher_id: str = None) -> bool:
        """Update call status."""
        try:
            with self._get_connection() as conn:
                if dispatcher_id:
                    conn.execute("""
                        UPDATE call_queue 
                        SET status = ?, dispatcher_id = ?
                        WHERE call_id = ?
                    """, (status, dispatcher_id, call_id))
                else:
                    conn.execute("""
                        UPDATE call_queue SET status = ? WHERE call_id = ?
                    """, (status, call_id))
                conn.commit()
            return True
        except Exception as e:
            logger.error(f"Error updating call status: {e}")
            return False
    
    def add_dispatch_action(self, call_id: str, action: Dict) -> bool:
        """Add dispatch action to call."""
        try:
            with self._get_connection() as conn:
                # Get current actions
                row = conn.execute(
                    "SELECT dispatch_actions FROM call_queue WHERE call_id = ?",
                    (call_id,)
                ).fetchone()
                
                if row:
                    actions = json.loads(row['dispatch_actions']) if row['dispatch_actions'] else []
                    actions.append(action)
                    
                    conn.execute("""
                        UPDATE call_queue SET dispatch_actions = ? WHERE call_id = ?
                    """, (json.dumps(actions), call_id))
                    conn.commit()
            return True
        except Exception as e:
            logger.error(f"Error adding dispatch action: {e}")
            return False
    
    def get_call_history(self, limit: int = 100) -> List[Dict]:
        """Get call history (all statuses)."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM call_queue 
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,)).fetchall()
            
            return [dict(row) for row in rows]
    
    def get_queue_stats(self) -> Dict:
        """Get queue statistics."""
        with self._get_connection() as conn:
            stats = {}
            
            # Total in queue
            stats['total_queued'] = conn.execute("""
                SELECT COUNT(*) FROM call_queue 
                WHERE status IN ('queued', 'ai_handling')
            """).fetchone()[0]
            
            # By severity
            rows = conn.execute("""
                SELECT severity, COUNT(*) as count FROM call_queue 
                WHERE status IN ('queued', 'ai_handling')
                GROUP BY severity ORDER BY severity DESC
            """).fetchall()
            stats['by_severity'] = {row['severity']: row['count'] for row in rows}
            
            # Critical count
            stats['critical_count'] = conn.execute("""
                SELECT COUNT(*) FROM call_queue 
                WHERE severity >= 4 AND status IN ('queued', 'ai_handling')
            """).fetchone()[0]
            
            # AI handled
            stats['ai_handled'] = conn.execute("""
                SELECT COUNT(*) FROM call_queue WHERE ai_handled = 1
            """).fetchone()[0]
            
            # Today's calls
            stats['today_total'] = conn.execute("""
                SELECT COUNT(*) FROM call_queue 
                WHERE DATE(timestamp) = DATE('now')
            """).fetchone()[0]
            
            # Dispatched today
            stats['dispatched_today'] = conn.execute("""
                SELECT COUNT(*) FROM call_queue 
                WHERE DATE(timestamp) = DATE('now') AND status = 'dispatched'
            """).fetchone()[0]
            
            return stats
    
    # -------------------------------------------------------------------------
    # Dispatch Operations
    # -------------------------------------------------------------------------
    
    def log_dispatch(self, dispatch_id: str, call_id: str, 
                     department: str, action: str) -> bool:
        """Log a dispatch action."""
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT INTO dispatch_logs (dispatch_id, call_id, department, action)
                    VALUES (?, ?, ?, ?)
                """, (dispatch_id, call_id, department, action))
                conn.commit()
            return True
        except Exception as e:
            logger.error(f"Error logging dispatch: {e}")
            return False
    
    def get_dispatches_for_call(self, call_id: str) -> List[Dict]:
        """Get all dispatches for a call."""
        with self._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM dispatch_logs WHERE call_id = ?
                ORDER BY timestamp DESC
            """, (call_id,)).fetchall()
            return [dict(row) for row in rows]

# ============================================================================
# PRIORITY QUEUE MANAGER
# ============================================================================

class PriorityQueueManager:
    """Manages the emergency call priority queue."""
    
    def __init__(self, db: CallCenterDB = None):
        self.db = db or CallCenterDB()
        self._lock = threading.Lock()
    
    def add_call(self, call: EmergencyCall) -> bool:
        """Add call to priority queue."""
        with self._lock:
            return self.db.add_to_queue(call)
    
    def get_next_critical(self) -> Optional[Dict]:
        """Get next critical call from queue."""
        queue = self.db.get_priority_queue(limit=1)
        if queue and queue[0]['severity'] >= 4:
            return queue[0]
        return None
    
    def get_queue(self, limit: int = 50) -> List[Dict]:
        """Get priority-sorted queue."""
        return self.db.get_priority_queue(limit)
    
    def update_status(self, call_id: str, status: str) -> bool:
        """Update call status."""
        return self.db.update_call_status(call_id, status)

# ============================================================================
# AI BOT HANDLER
# ============================================================================

class AIBotHandler:
    """
    AI Bot for handling overflow calls when dispatcher is busy.
    Automatically accepts, transcribes, and triages calls.
    """
    
    def __init__(self, queue_manager: PriorityQueueManager, 
                 triage_engine=None):
        self.queue_manager = queue_manager
        self.triage_engine = triage_engine
        self.active = True
        self._call_counter = 0
        self._lock = threading.Lock()
    
    def generate_call_id(self) -> str:
        """Generate unique call ID."""
        with self._lock:
            self._call_counter += 1
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            return f"CALL-{timestamp}-{self._call_counter:04d}"
    
    def generate_random_caller(self) -> str:
        """Generate random caller number for simulation."""
        return f"98765{random.randint(10000, 99999)}"
    
    def accept_call(self, transcript: str, caller_number: str = None,
                    audio_data: bytes = None) -> EmergencyCall:
        """
        Accept and process incoming call.
        
        Args:
            transcript: Call transcript (from audio or text)
            caller_number: Caller's phone number
            audio_data: Raw audio data (optional)
        
        Returns:
            Processed EmergencyCall object
        """
        if not caller_number:
            caller_number = self.generate_random_caller()
        
        call_id = self.generate_call_id()
        timestamp = datetime.now().isoformat()
        
        # Get caller profile
        caller_profile = self.queue_manager.db.get_caller_profile(caller_number)
        if not caller_profile:
            # Create new profile for unknown caller
            caller_profile = CallerProfile(
                phone_number=caller_number,
                name="Unknown Caller",
                area="Unknown"
            )
            self.queue_manager.db.create_or_update_caller(caller_profile)
        
        # Perform AI triage
        triage_result = None
        emergency_type = "unknown"
        severity = 3
        severity_label = "Medium"
        
        if self.triage_engine:
            triage_result = self.triage_engine.process(transcript)
            emergency_type = triage_result.get("classification", {}).get("category", "unknown")
            severity = triage_result.get("routing", {}).get("severity_level", 3)
            severity_label = triage_result.get("routing", {}).get("severity_label", "Medium")
        
        # Create emergency call
        call = EmergencyCall(
            call_id=call_id,
            caller_number=caller_number,
            emergency_number=EMERGENCY_NUMBER,
            transcript=transcript,
            emergency_type=emergency_type,
            severity=severity,
            severity_label=severity_label,
            timestamp=timestamp,
            status="ai_handling",
            ai_handled=True,
            caller_profile=asdict(caller_profile) if caller_profile else None,
            triage_result=triage_result
        )
        
        # Add to priority queue
        self.queue_manager.add_call(call)
        
        logger.info(f"🤖 AI Bot accepted call {call_id}: {emergency_type} (Severity: {severity})")
        
        return call
    
    def is_dispatcher_available(self) -> bool:
        """Check if any dispatcher is available."""
        # For simulation, return False 50% of time to trigger AI handling
        return random.random() > 0.5

# ============================================================================
# AUTO DISPATCH SYSTEM
# ============================================================================

class AutoDispatcher:
    """
    Automatic dispatch system for critical emergencies.
    Triggers appropriate emergency services based on severity and type.
    """
    
    DEPARTMENTS = {
        "ambulance": {
            "name": "Ambulance / Medical Services",
            "code": "AMB",
            "response_time": "5-10 mins"
        },
        "police": {
            "name": "Police Department",
            "code": "POL",
            "response_time": "8-15 mins"
        },
        "fire": {
            "name": "Fire Department",
            "code": "FIR",
            "response_time": "5-12 mins"
        }
    }
    
    EMERGENCY_DISPATCH_MAP = {
        "medical": ["ambulance"],
        "accident": ["ambulance", "police"],
        "fire": ["fire", "ambulance"],
        "crime": ["police", "ambulance"]
    }
    
    def __init__(self, db: CallCenterDB = None):
        self.db = db or CallCenterDB()
        self._dispatch_counter = 0
        self._lock = threading.Lock()
    
    def generate_dispatch_id(self) -> str:
        """Generate unique dispatch ID."""
        with self._lock:
            self._dispatch_counter += 1
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            return f"DISP-{timestamp}-{self._dispatch_counter:04d}"
    
    def should_auto_dispatch(self, severity: int) -> bool:
        """Check if auto-dispatch should be triggered."""
        return severity >= 4  # Critical or Severe
    
    def dispatch(self, call: Dict) -> List[Dict]:
        """
        Execute auto-dispatch for emergency call.
        
        Args:
            call: Emergency call dictionary
        
        Returns:
            List of dispatch actions taken
        """
        actions = []
        call_id = call.get('call_id')
        emergency_type = call.get('emergency_type', '').lower()
        severity = call.get('severity', 3)
        
        if not self.should_auto_dispatch(severity):
            return actions
        
        # Determine departments to dispatch
        departments = self.EMERGENCY_DISPATCH_MAP.get(
            emergency_type, 
            ["ambulance", "police"]  # Default for unknown
        )
        
        # For critical (5), dispatch all services
        if severity >= 5:
            departments = list(self.DEPARTMENTS.keys())
        
        # Create dispatch actions
        for dept_key in departments:
            dept_info = self.DEPARTMENTS.get(dept_key, {})
            dispatch_id = self.generate_dispatch_id()
            
            action = {
                "dispatch_id": dispatch_id,
                "department": dept_info.get("name", dept_key),
                "department_code": dept_info.get("code", dept_key.upper()[:3]),
                "action": f"AUTO-DISPATCH: {dept_info.get('name')} notified",
                "timestamp": datetime.now().isoformat(),
                "status": "dispatched",
                "estimated_response": dept_info.get("response_time", "10-15 mins"),
                "location": call.get('caller_profile', {}).get('area', 'Unknown'),
                "coordinates": {
                    "lat": call.get('caller_profile', {}).get('latitude', 0),
                    "lon": call.get('caller_profile', {}).get('longitude', 0)
                }
            }
            
            actions.append(action)
            
            # Log to database
            self.db.log_dispatch(dispatch_id, call_id, dept_key, action['action'])
            self.db.add_dispatch_action(call_id, action)
            
            logger.info(f"🚨 Auto-dispatched {dept_info.get('name')} for {call_id}")
        
        # Update call status
        self.db.update_call_status(call_id, "dispatched")
        
        return actions

# ============================================================================
# CALL CENTER CONTROLLER
# ============================================================================

class CallCenterController:
    """
    Main controller for the call center operations.
    Coordinates AI bot, queue, and dispatch systems.
    """
    
    def __init__(self, triage_engine=None):
        self.db = CallCenterDB()
        self.queue_manager = PriorityQueueManager(self.db)
        self.ai_bot = AIBotHandler(self.queue_manager, triage_engine)
        self.dispatcher = AutoDispatcher(self.db)
        self.emergency_number = EMERGENCY_NUMBER
    
    def process_incoming_call(self, transcript: str, 
                              caller_number: str = None,
                              audio_data: bytes = None) -> Dict:
        """
        Process incoming emergency call.
        
        Args:
            transcript: Call transcript
            caller_number: Caller phone number
            audio_data: Raw audio data (optional)
        
        Returns:
            Complete call processing result
        """
        # Accept call via AI bot
        call = self.ai_bot.accept_call(transcript, caller_number, audio_data)
        
        # Auto-dispatch if needed
        dispatch_actions = []
        if self.dispatcher.should_auto_dispatch(call.severity):
            call_dict = call.to_dict()
            dispatch_actions = self.dispatcher.dispatch(call_dict)
        
        return {
            "success": True,
            "call": call.to_dict(),
            "emergency_number": self.emergency_number,
            "ai_handled": call.ai_handled,
            "dispatch_actions": dispatch_actions,
            "queue_position": self._get_queue_position(call.call_id)
        }
    
    def _get_queue_position(self, call_id: str) -> int:
        """Get call's position in priority queue."""
        queue = self.queue_manager.get_queue()
        for i, call in enumerate(queue, 1):
            if call.get('call_id') == call_id:
                return i
        return 0
    
    def get_dashboard_data(self) -> Dict:
        """Get all data needed for command center dashboard."""
        return {
            "emergency_number": self.emergency_number,
            "queue": self.queue_manager.get_queue(limit=50),
            "stats": self.db.get_queue_stats(),
            "recent_dispatches": self._get_recent_dispatches(),
            "timestamp": datetime.now().isoformat()
        }
    
    def _get_recent_dispatches(self, limit: int = 20) -> List[Dict]:
        """Get recent dispatch actions."""
        with self.db._get_connection() as conn:
            rows = conn.execute("""
                SELECT * FROM dispatch_logs 
                ORDER BY timestamp DESC LIMIT ?
            """, (limit,)).fetchall()
            return [dict(row) for row in rows]
    
    def get_caller_profile(self, phone_number: str) -> Optional[Dict]:
        """Get caller profile."""
        profile = self.db.get_caller_profile(phone_number)
        return asdict(profile) if profile else None
    
    def get_call_details(self, call_id: str) -> Optional[Dict]:
        """Get full call details."""
        call = self.db.get_call(call_id)
        if call:
            call['dispatches'] = self.db.get_dispatches_for_call(call_id)
        return call

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("📞 RAPID-100 Call Center Module Test")
    print("=" * 60)
    print(f"Emergency Number: {EMERGENCY_NUMBER}")
    print()
    
    # Import triage engine for testing
    from classifier import TriageEngine
    triage_engine = TriageEngine()
    
    # Initialize controller with triage engine
    controller = CallCenterController(triage_engine)
    
    # Test calls
    test_emergencies = [
        ("There's been a major accident on the highway! Multiple cars involved, people are injured!", None),
        ("My father is having a heart attack! He's not breathing!", "9876543210"),
        ("Fire in the building! 3rd floor, people trapped!", "9876543211"),
        ("Someone is breaking into my house! Please help!", "9876543212"),
        ("Minor car scratch in parking lot", "9876543213"),
    ]
    
    print("Processing test calls...")
    print("-" * 60)
    
    for transcript, caller in test_emergencies:
        result = controller.process_incoming_call(transcript, caller)
        call = result['call']
        print(f"\n📞 Call ID: {call['call_id']}")
        print(f"   Caller: {call['caller_number']}")
        print(f"   Type: {call['emergency_type'].upper()}")
        print(f"   Severity: {call['severity']} - {call['severity_label']}")
        print(f"   AI Handled: {'Yes' if call['ai_handled'] else 'No'}")
        if result['dispatch_actions']:
            print(f"   🚨 Auto-Dispatched: {', '.join([a['department'] for a in result['dispatch_actions']])}")
    
    print("\n" + "=" * 60)
    print("📊 Dashboard Data")
    print("=" * 60)
    
    dashboard = controller.get_dashboard_data()
    stats = dashboard['stats']
    print(f"Total in Queue: {stats['total_queued']}")
    print(f"Critical Calls: {stats['critical_count']}")
    print(f"AI Handled: {stats['ai_handled']}")
    print(f"Today's Total: {stats['today_total']}")
    
    print("\n✅ Call Center Module Ready!")
