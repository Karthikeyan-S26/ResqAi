"""
RAPID-100 Test Script
=====================
Test the emergency triage system with sample inputs.
"""

import requests
import json
import time
from datetime import datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# API endpoint
BASE_URL = "http://localhost:5000"

# Create session with retry logic
def get_session():
    """Create requests session with retry logic for connection issues."""
    session = requests.Session()
    retry_strategy = Retry(
        total=5,
        backoff_factor=1.5,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET", "POST", "PUT"],
        connect=5,  # Retry on connection errors
        read=3,     # Retry on read errors
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

API_SESSION = get_session()

# Test emergency call transcripts
TEST_CASES = [
    {
        "description": "Critical Medical Emergency",
        "text": "My father is having a heart attack! He's clutching his chest and can't breathe! Please send help immediately!",
        "expected_category": "medical",
        "expected_severity_min": 4
    },
    {
        "description": "Severe Fire Emergency",
        "text": "FIRE! The apartment building at Main Street is on fire! Flames spreading fast, people trapped on the third floor!",
        "expected_category": "fire",
        "expected_severity_min": 4
    },
    {
        "description": "Road Accident",
        "text": "There's been a major accident on Highway 45. A truck hit a car, the car is overturned. Multiple people injured, someone is bleeding heavily.",
        "expected_category": "accident",
        "expected_severity_min": 3
    },
    {
        "description": "Crime - Robbery",
        "text": "Someone is breaking into my neighbor's house right now! I can see two men with weapons. Please send police immediately!",
        "expected_category": "crime",
        "expected_severity_min": 4
    },
    {
        "description": "Tamil Mixed - Medical",
        "text": "En amma mayangi vizhundhanga! Sugar patient, breathing problem varudhu. Ambulance anuppunga please!",
        "expected_category": "medical",
        "expected_severity_min": 3
    },
    {
        "description": "Tamil Mixed - Accident",
        "text": "Periya accident aayidichu MG Road la! Bike and lorry collision. Ratham adhigama varudhu, avasaram!",
        "expected_category": "accident",
        "expected_severity_min": 4
    },
    {
        "description": "Minor Incident",
        "text": "There's a small fire in the kitchen, I put it out but there's some smoke. Just wanted to report it.",
        "expected_category": "fire",
        "expected_severity_min": 1
    },
    {
        "description": "Noisy Input",
        "text": "[background noise] hello? There's been an accident [static] someone hurt badly [muffled] please come fast",
        "expected_category": "accident",
        "expected_severity_min": 3
    }
]

def test_health():
    """Test API health endpoint with retry."""
    print("\n🔍 Testing Health Endpoint...")
    for attempt in range(3):
        try:
            response = API_SESSION.get(f"{BASE_URL}/api/health", timeout=10)
            data = response.json()
            
            if data.get("status") == "healthy":
                print("✅ API is healthy")
                return True
            else:
                print("❌ API health check failed")
                return False
        except Exception as e:
            if attempt < 2:
                print(f"⚠️  Connection issue, retrying...")
                time.sleep(2)
                continue
            print(f"❌ Cannot connect to API: {e}")
            return False

def test_text_processing(text, description, max_retries=5):
    """Test text processing endpoint with robust retry logic."""
    print(f"\n📞 Testing: {description}")
    print(f"   Input: \"{text[:60]}...\"")
    
    for attempt in range(max_retries):
        try:
            response = API_SESSION.post(
                f"{BASE_URL}/api/process/text",
                json={"text": text},
                headers={"Content-Type": "application/json"},
                timeout=60
            )
            
            data = response.json()
            
            if data.get("success"):
                result = data.get("result", {})
                classification = result.get("classification", {})
                routing = result.get("routing", {})
                
                print(f"   ✅ Category: {classification.get('category', 'N/A').upper()}")
                print(f"   ✅ Severity: {routing.get('severity_level', 'N/A')} - {routing.get('severity_label', 'N/A')}")
                print(f"   ✅ Departments: {', '.join([d['name'] for d in routing.get('departments', [])])}")
                print(f"   ✅ Triage ID: {result.get('triage_id', 'N/A')}")
                
                return True, result
            else:
                print(f"   ❌ Error: {data.get('error', 'Unknown error')}")
                return False, None
                
        except (requests.exceptions.ConnectionError, 
                requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ReadTimeout) as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2  # Exponential backoff
                print(f"   ⚠️  Connection issue, waiting {wait_time}s then retrying ({attempt + 2}/{max_retries})...")
                time.sleep(wait_time)
                continue
            else:
                print(f"   ❌ Request failed after {max_retries} attempts: {type(e).__name__}")
                return False, None
        except Exception as e:
            print(f"   ❌ Request failed: {type(e).__name__}: {e}")
            return False, None
    
    return False, None

def test_preview_classification(text):
    """Test preview classification (no database save)."""
    try:
        response = API_SESSION.post(
            f"{BASE_URL}/api/classify/preview",
            json={"text": text},
            headers={"Content-Type": "application/json"},
            timeout=15
        )
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}

def test_get_calls():
    """Test getting call history."""
    print("\n📊 Testing Call History...")
    try:
        response = API_SESSION.get(f"{BASE_URL}/api/calls?limit=5", timeout=15)
        data = response.json()
        
        if data.get("success"):
            calls = data.get("calls", [])
            print(f"   ✅ Retrieved {len(calls)} calls")
            for call in calls[:3]:
                print(f"      - {call.get('triage_id')}: {call.get('category')} ({call.get('status')})")
            return True
        else:
            print(f"   ❌ Error: {data.get('error')}")
            return False
    except Exception as e:
        print(f"   ❌ Request failed: {e}")
        return False

def test_statistics():
    """Test statistics endpoint."""
    print("\n📈 Testing Statistics...")
    try:
        response = API_SESSION.get(f"{BASE_URL}/api/stats", timeout=15)
        data = response.json()
        
        if data.get("success"):
            stats = data.get("statistics", {})
            print(f"   ✅ Total Calls: {stats.get('total_calls', 0)}")
            print(f"   ✅ Today's Calls: {stats.get('today_calls', 0)}")
            print(f"   ✅ Critical Pending: {stats.get('critical_calls', 0)}")
            return True
        else:
            print(f"   ❌ Error: {data.get('error')}")
            return False
    except Exception as e:
        print(f"   ❌ Request failed: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("🚨 RAPID-100 System Test Suite")
    print("=" * 60)
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🌐 API URL: {BASE_URL}")
    
    # Track results
    results = {
        "passed": 0,
        "failed": 0,
        "tests": []
    }
    
    # Test 1: Health check
    if test_health():
        results["passed"] += 1
    else:
        results["failed"] += 1
        print("\n⚠️  Cannot proceed without healthy API. Make sure server is running!")
        print("   Run: python app.py")
        return results
    
    # Test 2: Text processing for each test case
    print("\n" + "=" * 60)
    print("🧪 Testing Emergency Classification")
    print("=" * 60)
    
    for test_case in TEST_CASES:
        success, result = test_text_processing(
            test_case["text"],
            test_case["description"]
        )
        
        # Small delay between tests to let Flask debug reloader stabilize
        time.sleep(0.5)
        
        if success:
            # Verify expectations
            classification = result.get("classification", {})
            routing = result.get("routing", {})
            
            category_match = classification.get("category") == test_case["expected_category"]
            severity_match = routing.get("severity_level", 0) >= test_case["expected_severity_min"]
            
            if category_match and severity_match:
                results["passed"] += 1
                print("   ✓ Expectations met")
            else:
                results["failed"] += 1
                if not category_match:
                    print(f"   ⚠️  Category mismatch: expected {test_case['expected_category']}")
                if not severity_match:
                    print(f"   ⚠️  Severity too low: expected >= {test_case['expected_severity_min']}")
        else:
            results["failed"] += 1
    
    # Test 3: Call history
    if test_get_calls():
        results["passed"] += 1
    else:
        results["failed"] += 1
    
    # Test 4: Statistics
    if test_statistics():
        results["passed"] += 1
    else:
        results["failed"] += 1
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 Test Summary")
    print("=" * 60)
    print(f"   ✅ Passed: {results['passed']}")
    print(f"   ❌ Failed: {results['failed']}")
    print(f"   📊 Total:  {results['passed'] + results['failed']}")
    
    if results["failed"] == 0:
        print("\n🎉 All tests passed!")
    else:
        print(f"\n⚠️  {results['failed']} test(s) failed")
    
    return results

# ============================================
# Main
# ============================================

if __name__ == "__main__":
    run_all_tests()
