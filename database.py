"""
RAPID-100 Database Module
=========================
SQLite database for storing emergency call records.
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database path
BASE_DIR = Path(__file__).parent
DATABASE_PATH = BASE_DIR / "rapid100.db"

# ============================================================================
# DATABASE SCHEMA
# ============================================================================

SCHEMA = """
-- Emergency Calls Table
CREATE TABLE IF NOT EXISTS emergency_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    triage_id TEXT UNIQUE NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    
    -- Audio/Input Info
    audio_filename TEXT,
    audio_duration REAL,
    
    -- Transcription
    transcript TEXT NOT NULL,
    detected_language TEXT,
    
    -- Classification
    category TEXT NOT NULL,
    category_confidence REAL,
    severity INTEGER NOT NULL,
    severity_label TEXT,
    
    -- Routing
    primary_department TEXT,
    all_departments TEXT,  -- JSON array
    priority_score INTEGER,
    expected_response_time TEXT,
    
    -- Status
    status TEXT DEFAULT 'new',  -- new, dispatched, resolved, cancelled
    dispatcher_notes TEXT,
    resolved_at DATETIME,
    
    -- Full result JSON for reference
    full_result TEXT
);

-- Indexes for faster queries
CREATE INDEX IF NOT EXISTS idx_timestamp ON emergency_calls(timestamp);
CREATE INDEX IF NOT EXISTS idx_category ON emergency_calls(category);
CREATE INDEX IF NOT EXISTS idx_severity ON emergency_calls(severity);
CREATE INDEX IF NOT EXISTS idx_status ON emergency_calls(status);
CREATE INDEX IF NOT EXISTS idx_triage_id ON emergency_calls(triage_id);

-- Statistics view
CREATE VIEW IF NOT EXISTS call_statistics AS
SELECT 
    DATE(timestamp) as date,
    category,
    COUNT(*) as call_count,
    AVG(severity) as avg_severity,
    SUM(CASE WHEN severity >= 4 THEN 1 ELSE 0 END) as critical_count
FROM emergency_calls
GROUP BY DATE(timestamp), category;
"""

# ============================================================================
# DATABASE MANAGER
# ============================================================================

class DatabaseManager:
    """
    Manages SQLite database operations for RAPID-100.
    """
    
    def __init__(self, db_path: str = None):
        """
        Initialize database manager.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path) if db_path else DATABASE_PATH
        self._init_database()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection with row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        """Initialize database with schema."""
        try:
            with self._get_connection() as conn:
                conn.executescript(SCHEMA)
                conn.commit()
            logger.info(f"✅ Database initialized: {self.db_path}")
        except Exception as e:
            logger.error(f"Database initialization error: {e}")
            raise
    
    def save_call(self, triage_result: Dict[str, Any]) -> int:
        """
        Save emergency call triage result to database.
        
        Args:
            triage_result: Full triage result from TriageEngine
        
        Returns:
            ID of inserted record
        """
        classification = triage_result.get("classification", {})
        routing = triage_result.get("routing", {})
        
        data = {
            "triage_id": triage_result.get("triage_id"),
            "timestamp": triage_result.get("timestamp", datetime.now().isoformat()),
            "audio_filename": triage_result.get("audio_filename"),
            "audio_duration": triage_result.get("audio_duration"),
            "transcript": classification.get("original_text", ""),
            "detected_language": triage_result.get("language", "en"),
            "category": classification.get("category"),
            "category_confidence": classification.get("category_confidence"),
            "severity": routing.get("severity_level"),
            "severity_label": routing.get("severity_label"),
            "primary_department": routing.get("primary_department"),
            "all_departments": json.dumps([d["department_id"] for d in routing.get("departments", [])]),
            "priority_score": routing.get("priority_score"),
            "expected_response_time": routing.get("expected_response_time"),
            "status": "new",
            "full_result": json.dumps(triage_result)
        }
        
        sql = """
            INSERT INTO emergency_calls (
                triage_id, timestamp, audio_filename, audio_duration,
                transcript, detected_language, category, category_confidence,
                severity, severity_label, primary_department, all_departments,
                priority_score, expected_response_time, status, full_result
            ) VALUES (
                :triage_id, :timestamp, :audio_filename, :audio_duration,
                :transcript, :detected_language, :category, :category_confidence,
                :severity, :severity_label, :primary_department, :all_departments,
                :priority_score, :expected_response_time, :status, :full_result
            )
        """
        
        try:
            with self._get_connection() as conn:
                cursor = conn.execute(sql, data)
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            logger.error(f"Error saving call: {e}")
            raise
    
    def get_call(self, triage_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific call by triage ID."""
        sql = "SELECT * FROM emergency_calls WHERE triage_id = ?"
        
        with self._get_connection() as conn:
            row = conn.execute(sql, (triage_id,)).fetchone()
            if row:
                return dict(row)
        return None
    
    def get_recent_calls(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get most recent emergency calls."""
        sql = """
            SELECT * FROM emergency_calls 
            ORDER BY timestamp DESC 
            LIMIT ?
        """
        
        with self._get_connection() as conn:
            rows = conn.execute(sql, (limit,)).fetchall()
            return [dict(row) for row in rows]
    
    def get_calls_by_status(self, status: str) -> List[Dict[str, Any]]:
        """Get calls filtered by status."""
        sql = """
            SELECT * FROM emergency_calls 
            WHERE status = ?
            ORDER BY timestamp DESC
        """
        
        with self._get_connection() as conn:
            rows = conn.execute(sql, (status,)).fetchall()
            return [dict(row) for row in rows]
    
    def get_calls_by_severity(self, min_severity: int) -> List[Dict[str, Any]]:
        """Get calls with severity >= min_severity."""
        sql = """
            SELECT * FROM emergency_calls 
            WHERE severity >= ?
            ORDER BY severity DESC, timestamp DESC
        """
        
        with self._get_connection() as conn:
            rows = conn.execute(sql, (min_severity,)).fetchall()
            return [dict(row) for row in rows]
    
    def update_status(
        self, 
        triage_id: str, 
        status: str, 
        notes: str = None
    ) -> bool:
        """Update call status."""
        sql = """
            UPDATE emergency_calls 
            SET status = ?, dispatcher_notes = ?,
                resolved_at = CASE WHEN ? = 'resolved' THEN CURRENT_TIMESTAMP ELSE resolved_at END
            WHERE triage_id = ?
        """
        
        try:
            with self._get_connection() as conn:
                conn.execute(sql, (status, notes, status, triage_id))
                conn.commit()
                return True
        except Exception as e:
            logger.error(f"Error updating status: {e}")
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get overall statistics."""
        stats = {}
        
        with self._get_connection() as conn:
            # Total calls
            stats["total_calls"] = conn.execute(
                "SELECT COUNT(*) FROM emergency_calls"
            ).fetchone()[0]
            
            # Calls by category
            rows = conn.execute("""
                SELECT category, COUNT(*) as count 
                FROM emergency_calls 
                GROUP BY category
            """).fetchall()
            stats["by_category"] = {row["category"]: row["count"] for row in rows}
            
            # Calls by severity
            rows = conn.execute("""
                SELECT severity, COUNT(*) as count 
                FROM emergency_calls 
                GROUP BY severity
            """).fetchall()
            stats["by_severity"] = {row["severity"]: row["count"] for row in rows}
            
            # Calls by status
            rows = conn.execute("""
                SELECT status, COUNT(*) as count 
                FROM emergency_calls 
                GROUP BY status
            """).fetchall()
            stats["by_status"] = {row["status"]: row["count"] for row in rows}
            
            # Today's calls
            stats["today_calls"] = conn.execute("""
                SELECT COUNT(*) FROM emergency_calls 
                WHERE DATE(timestamp) = DATE('now')
            """).fetchone()[0]
            
            # Critical calls (severity >= 4)
            stats["critical_calls"] = conn.execute("""
                SELECT COUNT(*) FROM emergency_calls 
                WHERE severity >= 4 AND status = 'new'
            """).fetchone()[0]
            
            # Average severity
            result = conn.execute("""
                SELECT AVG(severity) FROM emergency_calls
            """).fetchone()[0]
            stats["avg_severity"] = round(result, 2) if result else 0
        
        return stats
    
    def clear_all(self):
        """Clear all records (use with caution!)."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM emergency_calls")
            conn.commit()
        logger.warning("⚠️ All records cleared from database")

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("🗄️ RAPID-100 Database Module")
    print("=" * 50)
    
    # Initialize database
    db = DatabaseManager()
    
    # Test with sample data
    sample_result = {
        "triage_id": "RAPID-TEST-0001",
        "timestamp": datetime.now().isoformat(),
        "classification": {
            "original_text": "Test emergency call",
            "category": "medical",
            "category_confidence": 0.95,
        },
        "routing": {
            "severity_level": 4,
            "severity_label": "Severe",
            "primary_department": "ambulance",
            "departments": [{"department_id": "ambulance"}],
            "priority_score": 85,
            "expected_response_time": "5-10 mins"
        }
    }
    
    # Save test record
    try:
        record_id = db.save_call(sample_result)
        print(f"✅ Saved test record with ID: {record_id}")
    except:
        print("ℹ️ Test record already exists")
    
    # Get statistics
    stats = db.get_statistics()
    print(f"\n📊 Database Statistics:")
    print(f"   Total calls: {stats['total_calls']}")
    print(f"   Today's calls: {stats['today_calls']}")
    print(f"   Critical pending: {stats['critical_calls']}")
    
    print(f"\n✅ Database ready at: {DATABASE_PATH}")
