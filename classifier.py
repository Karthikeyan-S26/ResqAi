"""
RAPID-100 Emergency Classifier & Router
========================================
Classifies emergency type, assigns severity, and routes to appropriate department.
Uses hybrid ML + keyword-based approach for robust classification.
"""

import re
import joblib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"

# ============================================================================
# SEVERITY KEYWORDS (English + Tamil transliterations)
# ============================================================================

CRITICAL_KEYWORDS = {
    5: [  # Critical - Life threatening, immediate danger
        # English - Death/dying
        "dying", "dead", "death", "deceased", "passed away", "lifeless",
        # English - Breathing/cardiac
        "not breathing", "can't breathe", "cannot breathe", "stopped breathing",
        "no pulse", "heart attack", "heart stopped", "cardiac arrest", "heart failure",
        # English - Severe trauma
        "massive bleeding", "blood everywhere", "heavy blood loss",
        "explosion", "exploded", "collapsed building", "building collapsed",
        "shooting", "shot", "stabbed", "gunshot", "bullet", "gunfire",
        "multiple casualties", "mass casualty", "many injured", "many dead",
        # English - Entrapment/danger
        "trapped", "pinned", "crushed", "stuck under", "drowning", "underwater",
        "suicide", "jumping", "bomb", "terrorist", "active shooter",
        # English - Urgency phrases
        "going to die", "will die", "hurry please", "come fast", "immediately",
        # Tamil - Death
        "saavu", "seththu", "sethu", "marinam", "maranam", "irandhu", "irantha",
        "uyir pona", "uyir pochu", "udal illai",
        # Tamil - Breathing/cardiac
        "moochu illa", "moochu varathu", "moochu vidala", "idhayam nirundhuchu",
        # Tamil - Severe injury
        "ratham adhigam", "romba ratham", "vedikkai", "kudal velila",
        # Tamil - Urgency
        "seekiram vaa", "udane vaa", "yaaraavathu help"
    ],
    4: [  # Severe - Urgent attention needed
        # English - Unconsciousness
        "unconscious", "passed out", "fainted", "not responding", "unresponsive",
        "collapsed", "fell down", "on the ground", "not moving",
        # English - Severe bleeding/injury
        "severe bleeding", "bleeding heavily", "bleeding a lot", "won't stop bleeding",
        "broken bone", "bone sticking out", "compound fracture", "fracture",
        "severe pain", "extreme pain", "screaming in pain", "agony",
        "head injury", "head wound", "skull",
        # English - Fire/burn
        "burning", "on fire", "engulfed", "spreading fire", "flames spreading",
        "trapped in fire", "smoke inhalation", "can't see",
        # English - Crime severity
        "gang", "armed", "weapon", "knife", "gun", "hostage", "kidnapped",
        "kidnapping", "assault", "attacking", "beaten", "beating",
        "domestic violence", "abduction",
        # Tamil - Unconscious
        "mayangi", "mayangiduchu", "mayangi vizhundhanga", "vizhundhu",
        "ninaivilla", "ninaivai izhanthu",
        # Tamil - Severe injury
        "periya kaayam", "romba vali", "thangala", "kashtam", "adhigama valikuthu",
        "elumbu murinjiduchu", "ratham varudhu",
        # Tamil - Fire
        "thee paravirudhu", "thee pidichiduchi", "neruppu",
        # Tamil - Urgency
        "avasaram", "emergency", "urgent", "udanadi"
    ],
    3: [  # High - Needs quick response
        # English - General injury
        "injured", "hurt", "wound", "wounded", "bleeding", "cut", "laceration",
        "pain", "painful", "hurts", "aching",
        # English - Fire/smoke
        "smoke", "flames", "fire", "burning smell", "gas smell", "gas leak",
        # English - Crime/conflict
        "fight", "fighting", "robbery", "robbing", "theft", "stealing",
        "break in", "breaking in", "intruder", "burglar",
        # English - Accident
        "accident", "crash", "collision", "hit", "impact", "overturned",
        "attack", "attacked",
        # Tamil
        "kaayam", "kaayapaduthu", "vali", "valikuthu", "puhai",
        "adichaan", "adichu", "ottu", "ottuduchu", "thirudan", "thiruttu",
        "sandai", "sandaiyil"
    ],
    2: [  # Moderate - Standard response
        # English
        "minor injury", "small cut", "small fire", "put out", "extinguished",
        "suspicious", "possible", "might be", "think there is",
        "not sure", "concerned", "worried", "seems like",
        "minor accident", "fender bender", "small scratch",
        # Tamil
        "konjam", "sirithu", "chinna", "sandegam", "theriyala"
    ],
    1: [  # Low - Non-emergency / Information
        # English
        "information", "inquiry", "question", "asking", "wanted to know",
        "noise complaint", "parking", "advice", "just asking", "report",
        "already resolved", "already handled", "false alarm",
        # Tamil
        "kelvi", "thagaval", "vishayam", "sollunga"
    ]
}

EMERGENCY_KEYWORDS = {
    "accident": [
        # English - General accident terms
        "accident", "crash", "collision", "hit", "impact", "smash", "wreck",
        # English - Vehicle specific
        "vehicle", "car", "bike", "motorcycle", "truck", "lorry", "bus", "auto",
        "car accident", "bike accident", "road accident", "vehicle accident",
        "traffic accident", "highway accident",
        # English - Accident types
        "overturned", "rollover", "flipped", "pile up", "pileup", "multi-car",
        "hit and run", "ran over", "run over", "knocked down", "crushed",
        "derailed", "train accident", "bus accident",
        # English - Location/context
        "on the road", "on highway", "intersection", "junction", "signal",
        # Tamil
        "vidapadha", "vibaththu", "vandi ottu", "car adichidu", "accident aayiduchu",
        "bike vizhundhu", "vandi vizhundhu", "lorry adichidu", "bus accident",
        "road la", "saalai", "highway la"
    ],
    "medical": [
        # English - Cardiac
        "heart", "heart attack", "cardiac", "chest pain", "chest tightness",
        # English - Respiratory
        "breathing", "breathless", "can't breathe", "asthma", "oxygen", "suffocating",
        # English - Neurological
        "stroke", "seizure", "convulsion", "fit", "epilepsy", "paralysis",
        # English - Consciousness
        "unconscious", "fainted", "collapsed", "passed out", "unresponsive",
        # English - Chronic conditions
        "diabetic", "sugar", "diabetes", "insulin", "hypoglycemia", "bp", "blood pressure",
        # English - Pregnancy/childbirth
        "pregnant", "labor", "delivery", "contractions", "water broke", "baby coming",
        # English - Choking/poison
        "choking", "swallowed", "allergic", "allergy", "anaphylaxis",
        "overdose", "poison", "poisoning", "drug", "pills",
        # English - General symptoms
        "vomiting", "fever", "high temperature", "covid", "bleeding",
        "severe pain", "abdominal pain", "headache", "dizziness",
        # Tamil
        "idhayam", "idhaya valippu", "moochu", "moochu thinaral",
        "mayangi", "mayangiduchu", "vizhunthanga", "vizhundhu",
        "prasavam", "delivery", "vayiru vali",
        "kaichal", "juram", "sugar patient", "sugar level",
        "vanthi", "vomit", "ratham", "ratham varudhu",
        "thalaivali", "mayakkam", "bp high", "bp low"
    ],
    "fire": [
        # English - Fire terms
        "fire", "burning", "burnt", "flames", "blaze", "inferno", "engulfed",
        "smoke", "smoky", "fumes",
        # English - Explosion/gas
        "explosion", "exploded", "blast", "gas leak", "lpg", "lpg leak",
        "cylinder", "gas cylinder", "propane",
        # English - Electrical
        "electrical", "electrical fire", "short circuit", "sparks", "wiring",
        # English - Types of fire
        "wildfire", "forest fire", "bush fire", "building fire", "house fire",
        "kitchen fire", "factory fire", "warehouse fire",
        # English - Context
        "spreading", "spreading fast", "out of control", "people trapped",
        # Tamil
        "thee", "theeyil", "neruppu", "puhai", "pudikuthu",
        "cylinder vedichi", "cylinder blast", "gas leak",
        "current short", "wire pudichiduchi"
    ],
    "crime": [
        # English - Theft/robbery
        "robbery", "robbing", "theft", "stealing", "stolen", "thief", "robber",
        "burglar", "burglary", "break in", "breaking in", "intruder",
        "looting", "pickpocket", "snatching",
        # English - Violence/assault
        "attack", "attacking", "assault", "assaulted", "fight", "fighting",
        "beating", "beaten", "hitting", "punching", "violence",
        "domestic violence", "abuse",
        # English - Weapons
        "weapon", "gun", "knife", "pistol", "rifle", "machete", "blade",
        # English - Serious crimes
        "murder", "murdered", "killed", "killing", "homicide",
        "kidnap", "kidnapped", "kidnapping", "abduction", "abducted",
        "hostage", "ransom",
        # English - Harassment
        "threatening", "threats", "stalking", "stalker",
        "harassment", "harassing", "eve teasing", "molestation",
        # English - Suspicious activity
        "suspicious", "prowler", "trespassing", "vandalism",
        # Tamil
        "thirudan", "thiruttu", "kolai", "adichaan", "adichu",
        "kaththi", "knife", "thuppaakki", "gun",
        "bayam", "bayapaduthu", "kidnap", "kaththi eduthu",
        "sandai", "adikuthu", "kolaipannu"
    ]
}

# Phrases that strongly indicate specific categories (multi-word detection)
STRONG_CATEGORY_PHRASES = {
    "medical": [
        "heart attack", "chest pain", "can't breathe", "not breathing",
        "having a stroke", "sugar patient", "diabetic emergency",
        "pregnant woman", "going into labor", "water broke",
        "drug overdose", "took pills", "allergic reaction",
        "mayangi vizhundhu", "moochu varathu"
    ],
    "fire": [
        "building on fire", "house on fire", "flames spreading",
        "gas leak", "cylinder blast", "short circuit",
        "people trapped", "can't escape", "smoke everywhere",
        "thee pudichiduchi", "neruppu paravirudhu"
    ],
    "accident": [
        "car accident", "road accident", "bike accident", "bus accident",
        "hit by", "ran over", "overturned", "collision on",
        "pile up", "multiple vehicles", "highway accident",
        "accident aayiduchu", "vandi ottu"
    ],
    "crime": [
        "breaking into", "broke into", "armed robbery",
        "holding hostage", "with a knife", "with a gun",
        "being attacked", "being beaten", "domestic violence",
        "thirudan vanthu", "adichu kolran"
    ]
}

# Risk indicators for enhanced assessment
RISK_INDICATORS = {
    "multiple_victims": [
        "multiple", "many people", "several", "crowd", "group", "everyone",
        "all of them", "children", "elderly", "pregnant", "baby", "infant",
        "school", "students", "passengers"
    ],
    "weapon_present": [
        "gun", "knife", "weapon", "armed", "firearm", "pistol", "rifle",
        "machete", "blade", "bomb", "explosive"
    ],
    "entrapment": [
        "trapped", "stuck", "pinned", "can't get out", "can't escape",
        "locked", "blocked", "collapsed", "debris"
    ],
    "hazardous_materials": [
        "gas leak", "chemical", "toxic", "fumes", "poison gas",
        "radioactive", "biohazard", "ammonia", "chlorine"
    ],
    "vulnerable_person": [
        "child", "children", "baby", "infant", "elderly", "old person",
        "pregnant", "disabled", "wheelchair", "blind", "deaf"
    ],
    "escalating_situation": [
        "spreading", "getting worse", "out of control", "escalating",
        "more people", "growing", "intensifying"
    ]
}

# Location type keywords for context
LOCATION_KEYWORDS = {
    "residential": ["house", "home", "apartment", "flat", "residence", "villa", "colony"],
    "commercial": ["office", "shop", "mall", "store", "market", "restaurant", "hotel"],
    "public": ["road", "street", "highway", "park", "beach", "station", "bus stop"],
    "institutional": ["school", "college", "hospital", "temple", "church", "mosque", "government"],
    "industrial": ["factory", "warehouse", "plant", "workshop", "construction"]
}

# Department routing rules
ROUTING_RULES = {
    "accident": {
        "primary": ["ambulance"],
        "secondary": ["police"],  # For traffic management
        "severity_threshold_for_multiple": 4
    },
    "medical": {
        "primary": ["ambulance"],
        "secondary": [],
        "severity_threshold_for_multiple": 5
    },
    "fire": {
        "primary": ["fire_department"],
        "secondary": ["ambulance"],  # In case of injuries
        "severity_threshold_for_multiple": 3
    },
    "crime": {
        "primary": ["police"],
        "secondary": ["ambulance"],  # If violence involved
        "severity_threshold_for_multiple": 4
    }
}

# ============================================================================
# EMERGENCY CLASSIFIER
# ============================================================================

class EmergencyClassifier:
    """
    Hybrid ML + Rule-based emergency classifier.
    Uses trained ML model as primary, with keyword fallback.
    """
    
    def __init__(self):
        """Initialize classifier with ML models."""
        self.category_model = None
        self.severity_model = None
        self.models_loaded = False
        self._last_keyword_matches = []  # For explainability
        self._last_severity_matches = []  # For explainability
        self._load_models()
    
    def _load_models(self):
        """Load trained ML models."""
        try:
            category_path = MODELS_DIR / "category_classifier.joblib"
            severity_path = MODELS_DIR / "severity_classifier.joblib"
            
            if category_path.exists() and severity_path.exists():
                self.category_model = joblib.load(category_path)
                self.severity_model = joblib.load(severity_path)
                self.models_loaded = True
                logger.info("✅ ML models loaded successfully")
            else:
                logger.warning("⚠️ ML models not found, using keyword-based classification")
                self.models_loaded = False
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            self.models_loaded = False
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess text."""
        # Convert to lowercase
        text = text.lower()
        # Remove noise markers
        text = re.sub(r'\[.*?\]', '', text)
        # Remove extra punctuation
        text = re.sub(r'[^\w\s\'\-]', ' ', text)
        # Normalize whitespace
        text = ' '.join(text.split())
        return text
    
    def _keyword_classify(self, text: str) -> Tuple[str, float]:
        """
        Classify emergency type using keyword and phrase matching.
        Returns category and confidence score.
        """
        text_lower = text.lower()
        scores = {}
        matched_keywords = {}
        
        # First check strong phrases (higher weight)
        for category, phrases in STRONG_CATEGORY_PHRASES.items():
            phrase_matches = [p for p in phrases if p in text_lower]
            if phrase_matches:
                scores[category] = scores.get(category, 0) + len(phrase_matches) * 3  # Higher weight for phrases
                matched_keywords[category] = matched_keywords.get(category, []) + phrase_matches
        
        # Then check individual keywords
        for category, keywords in EMERGENCY_KEYWORDS.items():
            keyword_matches = [kw for kw in keywords if kw in text_lower]
            scores[category] = scores.get(category, 0) + len(keyword_matches)
            matched_keywords[category] = matched_keywords.get(category, []) + keyword_matches
        
        if not any(scores.values()):
            return "medical", 0.5  # Default to medical if no match
        
        best_category = max(scores, key=scores.get)
        
        # Calculate confidence based on match quality
        total_matches = scores[best_category]
        second_best = sorted(scores.values(), reverse=True)[1] if len(scores) > 1 else 0
        
        # Higher confidence if clear winner vs competitors
        if total_matches > 0:
            dominance = (total_matches - second_best) / total_matches if total_matches > second_best else 0.5
            confidence = min(0.6 + (dominance * 0.4), 1.0)
        else:
            confidence = 0.5
        
        # Store matched keywords for explainability
        self._last_keyword_matches = matched_keywords.get(best_category, [])
        
        return best_category, confidence
    
    def _keyword_severity(self, text: str) -> Tuple[int, List[str]]:
        """
        Determine severity using keyword matching.
        Returns severity level (1-5) and matched keywords for explainability.
        """
        text_lower = text.lower()
        matched_keywords = []
        
        # Check from highest severity to lowest
        for severity in [5, 4, 3, 2, 1]:
            keywords = CRITICAL_KEYWORDS.get(severity, [])
            matches = [kw for kw in keywords if kw in text_lower]
            if matches:
                return severity, matches
        
        return 3, ["default assessment"]  # Default to moderate-high if no match
    
    def classify(self, text: str) -> Dict[str, Any]:
        """
        Classify emergency call text.
        
        Args:
            text: Emergency call transcript
        
        Returns:
            Dict with category, severity, confidence, and method used
        """
        processed_text = self._preprocess_text(text)
        
        result = {
            "original_text": text,
            "processed_text": processed_text,
            "timestamp": datetime.now().isoformat()
        }
        
        # Try ML classification first
        if self.models_loaded:
            try:
                # Category prediction
                category = self.category_model.predict([processed_text])[0]
                category_proba = self.category_model.predict_proba([processed_text])[0]
                category_confidence = float(max(category_proba))
                
                # Severity prediction
                severity = int(self.severity_model.predict([processed_text])[0])
                
                # Also get keyword matches for explainability
                _, _ = self._keyword_classify(processed_text)  # Populates _last_keyword_matches
                _, severity_matches = self._keyword_severity(processed_text)
                
                result.update({
                    "category": category,
                    "category_confidence": round(category_confidence, 3),
                    "severity": severity,
                    "classification_method": "ml_model",
                    "matched_keywords": self._last_keyword_matches[:5],
                    "severity_indicators": severity_matches[:3]
                })
                
            except Exception as e:
                logger.error(f"ML classification failed: {e}")
                # Fallback to keyword-based
                category, confidence = self._keyword_classify(processed_text)
                severity, severity_matches = self._keyword_severity(processed_text)
                
                result.update({
                    "category": category,
                    "category_confidence": round(confidence, 3),
                    "severity": severity,
                    "classification_method": "keyword_fallback",
                    "matched_keywords": self._last_keyword_matches[:5],
                    "severity_indicators": severity_matches[:3]
                })
        else:
            # Use keyword-based classification
            category, confidence = self._keyword_classify(processed_text)
            severity, severity_matches = self._keyword_severity(processed_text)
            
            result.update({
                "category": category,
                "category_confidence": round(confidence, 3),
                "severity": severity,
                "classification_method": "keyword_based",
                "matched_keywords": self._last_keyword_matches[:5],
                "severity_indicators": severity_matches[:3]
            })
        
        # Enhance severity with keyword detection (hybrid approach)
        keyword_severity, keyword_sev_matches = self._keyword_severity(processed_text)
        if keyword_severity > result["severity"]:
            result["severity"] = keyword_severity
            result["severity_enhanced"] = True
            result["severity_indicators"] = keyword_sev_matches[:3]
        
        # Add explainability summary
        result["explanation"] = self._generate_explanation(result)
        
        return result
    
    def _generate_explanation(self, result: Dict[str, Any]) -> str:
        """Generate human-readable explanation for the classification."""
        category = result.get("category", "unknown")
        severity = result.get("severity", 3)
        keywords = result.get("matched_keywords", [])
        sev_indicators = result.get("severity_indicators", [])
        
        # Build explanation
        parts = []
        
        # Category explanation
        if keywords:
            parts.append(f"Classified as {category.upper()} based on: {', '.join(keywords[:3])}")
        else:
            parts.append(f"Classified as {category.upper()}")
        
        # Severity explanation
        severity_labels = {5: "CRITICAL", 4: "SEVERE", 3: "HIGH", 2: "MODERATE", 1: "LOW"}
        if sev_indicators and sev_indicators[0] != "default assessment":
            parts.append(f"Severity {severity_labels.get(severity, 'UNKNOWN')} due to: {', '.join(sev_indicators[:2])}")
        else:
            parts.append(f"Severity assessed as {severity_labels.get(severity, 'UNKNOWN')}")
        
        return ". ".join(parts)

# ============================================================================
# EMERGENCY ROUTER
# ============================================================================

class EmergencyRouter:
    """
    Routes classified emergencies to appropriate departments.
    """
    
    DEPARTMENTS = {
        "ambulance": {
            "name": "Ambulance / Medical Services",
            "code": "AMB",
            "contact": "108",
            "icon": "🚑"
        },
        "fire_department": {
            "name": "Fire Department",
            "code": "FIRE",
            "contact": "101",
            "icon": "🚒"
        },
        "police": {
            "name": "Police Department",
            "code": "POL",
            "contact": "100",
            "icon": "🚓"
        }
    }
    
    SEVERITY_LABELS = {
        1: {"label": "Low", "color": "#4CAF50", "response_time": "30-60 mins"},
        2: {"label": "Moderate", "color": "#8BC34A", "response_time": "20-30 mins"},
        3: {"label": "High", "color": "#FFC107", "response_time": "10-20 mins"},
        4: {"label": "Severe", "color": "#FF9800", "response_time": "5-10 mins"},
        5: {"label": "Critical", "color": "#F44336", "response_time": "< 5 mins"}
    }
    
    def route(self, classification: Dict[str, Any]) -> Dict[str, Any]:
        """
        Determine department routing based on classification.
        
        Args:
            classification: Result from EmergencyClassifier.classify()
        
        Returns:
            Dict with routing information
        """
        category = classification.get("category", "medical")
        severity = classification.get("severity", 3)
        
        # Get routing rules for this category
        rules = ROUTING_RULES.get(category, ROUTING_RULES["medical"])
        
        # Determine which departments to dispatch
        departments = list(rules["primary"])
        
        # Add secondary departments for high severity
        if severity >= rules.get("severity_threshold_for_multiple", 4):
            departments.extend(rules.get("secondary", []))
        
        # For critical (5) emergencies, always dispatch all services
        if severity == 5:
            departments = ["ambulance", "fire_department", "police"]
        
        # Remove duplicates while preserving order
        departments = list(dict.fromkeys(departments))
        
        # Get department details
        department_details = [
            {
                **self.DEPARTMENTS[dept],
                "department_id": dept
            }
            for dept in departments
            if dept in self.DEPARTMENTS
        ]
        
        # Get severity info
        severity_info = self.SEVERITY_LABELS.get(severity, self.SEVERITY_LABELS[3])
        
        return {
            "departments": department_details,
            "primary_department": departments[0] if departments else "ambulance",
            "severity_level": severity,
            "severity_label": severity_info["label"],
            "severity_color": severity_info["color"],
            "expected_response_time": severity_info["response_time"],
            "multi_department_dispatch": len(departments) > 1,
            "category": category,
            "priority_score": self._calculate_priority_score(severity, category)
        }
    
    def _calculate_priority_score(self, severity: int, category: str) -> int:
        """
        Calculate overall priority score (1-100).
        Higher score = higher priority.
        """
        # Base score from severity (20 points each level)
        base_score = severity * 20
        
        # Category modifier
        category_modifier = {
            "fire": 5,      # Fires can spread quickly
            "medical": 3,   # Medical emergencies are time-sensitive  
            "accident": 2,
            "crime": 0
        }
        
        return min(base_score + category_modifier.get(category, 0), 100)

# ============================================================================
# MAIN TRIAGE ENGINE
# ============================================================================

class TriageEngine:
    """
    Main engine that combines classification and routing.
    Provides complete emergency triage results.
    """
    
    def __init__(self):
        """Initialize triage engine."""
        self.classifier = EmergencyClassifier()
        self.router = EmergencyRouter()
    
    def _detect_risk_indicators(self, text: str) -> Dict[str, Any]:
        """
        Detect risk indicators that may affect response priority.
        Returns dict with detected risks and severity modifier.
        """
        text_lower = text.lower()
        detected_risks = []
        severity_modifier = 0
        
        for risk_type, keywords in RISK_INDICATORS.items():
            matches = [kw for kw in keywords if kw in text_lower]
            if matches:
                detected_risks.append({
                    "type": risk_type.replace("_", " ").title(),
                    "indicators": matches[:2]
                })
                # Add severity modifier based on risk type
                if risk_type == "weapon_present":
                    severity_modifier = max(severity_modifier, 2)
                elif risk_type == "multiple_victims":
                    severity_modifier = max(severity_modifier, 1)
                elif risk_type == "entrapment":
                    severity_modifier = max(severity_modifier, 1)
                elif risk_type == "vulnerable_person":
                    severity_modifier = max(severity_modifier, 1)
                elif risk_type == "hazardous_materials":
                    severity_modifier = max(severity_modifier, 2)
                elif risk_type == "escalating_situation":
                    severity_modifier = max(severity_modifier, 1)
        
        return {
            "detected_risks": detected_risks,
            "risk_count": len(detected_risks),
            "severity_modifier": severity_modifier,
            "high_risk": len(detected_risks) >= 2 or severity_modifier >= 2
        }
    
    def _extract_location(self, text: str) -> Dict[str, Any]:
        """
        Extract location information from text.
        Returns dict with location type and any mentioned places.
        """
        text_lower = text.lower()
        location_type = "unknown"
        mentioned_places = []
        
        # Check location types
        for loc_type, keywords in LOCATION_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                location_type = loc_type
                mentioned_places.extend([kw for kw in keywords if kw in text_lower])
        
        # Extract potential addresses/landmarks (simple regex patterns)
        import re
        
        # Look for road/street names
        road_patterns = re.findall(r'(?:on |at |near )([a-zA-Z0-9\s]+(?:road|street|highway|lane|avenue|blvd|nagar|colony|cross))', text_lower)
        mentioned_places.extend(road_patterns)
        
        # Look for numbered locations
        number_patterns = re.findall(r'(?:floor|flat|house|shop|room)\s*(?:no\.?|number)?\s*(\d+)', text_lower)
        if number_patterns:
            mentioned_places.extend([f"unit {n}" for n in number_patterns[:2]])
        
        return {
            "location_type": location_type,
            "mentioned_places": list(set(mentioned_places))[:3],
            "has_location": bool(mentioned_places) or location_type != "unknown"
        }
    
    def _extract_key_details(self, text: str) -> List[str]:
        """
        Extract key actionable details from the transcript.
        """
        details = []
        text_lower = text.lower()
        
        # Number of people
        import re
        num_people = re.findall(r'(\d+)\s*(?:people|persons|men|women|children|injured|dead)', text_lower)
        if num_people:
            details.append(f"{num_people[0]} people mentioned")
        
        # Time references
        if any(w in text_lower for w in ["just now", "right now", "currently", "happening"]):
            details.append("Active/ongoing incident")
        
        # Caller state
        if any(w in text_lower for w in ["please", "help", "hurry", "fast", "quickly"]):
            details.append("Urgent caller tone")
        
        # Specific conditions
        if "not breathing" in text_lower or "can't breathe" in text_lower:
            details.append("Respiratory distress")
        if "unconscious" in text_lower or "passed out" in text_lower:
            details.append("Loss of consciousness")
        if "bleeding" in text_lower:
            details.append("Bleeding reported")
        if "trapped" in text_lower:
            details.append("Person trapped")
        if "spreading" in text_lower:
            details.append("Situation spreading")
        
        return details[:5]
    
    def process(self, text: str) -> Dict[str, Any]:
        """
        Process emergency text and provide full triage result.
        
        Args:
            text: Emergency call transcript
        
        Returns:
            Complete triage result with classification and routing
        """
        # Classify the emergency
        classification = self.classifier.classify(text)
        
        # Detect risk indicators
        risk_assessment = self._detect_risk_indicators(text)
        
        # Extract location info
        location_info = self._extract_location(text)
        
        # Extract key details
        key_details = self._extract_key_details(text)
        
        # Adjust severity based on risk indicators
        original_severity = classification.get("severity", 3)
        adjusted_severity = min(original_severity + risk_assessment["severity_modifier"], 5)
        if adjusted_severity != original_severity:
            classification["severity"] = adjusted_severity
            classification["severity_adjusted"] = True
            classification["original_severity"] = original_severity
        
        # Route to appropriate departments
        routing = self.router.route(classification)
        
        # Generate structured summary
        summary = self._generate_summary(classification, routing, risk_assessment, key_details)
        
        return {
            "classification": classification,
            "routing": routing,
            "risk_assessment": risk_assessment,
            "location": location_info,
            "key_details": key_details,
            "summary": summary,
            "triage_id": self._generate_triage_id(),
            "timestamp": datetime.now().isoformat()
        }
    
    def _generate_summary(
        self, 
        classification: Dict[str, Any], 
        routing: Dict[str, Any],
        risk_assessment: Dict[str, Any] = None,
        key_details: List[str] = None
    ) -> Dict[str, str]:
        """Generate human-readable summary for dispatchers."""
        dept_names = [d["name"] for d in routing["departments"]]
        dept_icons = " ".join([d["icon"] for d in routing["departments"]])
        
        # Build detailed description
        description_parts = [f"Detected {classification['category']} emergency with {routing['severity_label'].lower()} severity."]
        
        # Add risk warnings
        if risk_assessment and risk_assessment.get("high_risk"):
            risk_types = [r["type"] for r in risk_assessment.get("detected_risks", [])]
            if risk_types:
                description_parts.append(f"⚠️ RISK FACTORS: {', '.join(risk_types[:3])}")
        
        # Add key details
        if key_details:
            description_parts.append(f"Key info: {'; '.join(key_details[:3])}")
        
        # Generate dispatcher notes
        dispatcher_notes = []
        if routing.get("multi_department_dispatch"):
            dispatcher_notes.append("Multi-agency response required")
        if classification.get("severity_adjusted"):
            dispatcher_notes.append(f"Severity upgraded from {classification.get('original_severity')} due to risk factors")
        if risk_assessment and any(r["type"] == "Weapon Present" for r in risk_assessment.get("detected_risks", [])):
            dispatcher_notes.append("⚠️ ARMED SUSPECT - Exercise caution")
        if risk_assessment and any(r["type"] == "Vulnerable Person" for r in risk_assessment.get("detected_risks", [])):
            dispatcher_notes.append("Priority: Vulnerable person involved")
        
        return {
            "headline": f"{routing['severity_label'].upper()} {classification['category'].upper()} EMERGENCY",
            "description": " ".join(description_parts),
            "action": f"Dispatching: {', '.join(dept_names)}",
            "icons": dept_icons,
            "response_time": f"Expected response: {routing['expected_response_time']}",
            "dispatcher_notes": dispatcher_notes,
            "confidence": f"{int(classification.get('category_confidence', 0.5) * 100)}% confidence"
        }
    
    def _generate_triage_id(self) -> str:
        """Generate unique triage ID."""
        import random
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        random_suffix = random.randint(1000, 9999)
        return f"RAPID-{timestamp}-{random_suffix}"

# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("🚨 RAPID-100 Emergency Classifier & Router")
    print("=" * 60)
    
    # Initialize triage engine
    engine = TriageEngine()
    
    # Test cases
    test_cases = [
        "There's been a terrible accident on MG Road! People bleeding!",
        "My father is having a heart attack! He's not breathing!",
        "FIRE! Building is burning! People trapped inside!",
        "Someone broke into my house! They have a knife!",
        "En amma mayangi vizhundhanga. Ambulance anuppunga please!",
        "Small fender bender, minor scratch on my car",
        "Noise complaint, neighbor playing loud music",
    ]
    
    print("\n🧪 Testing Emergency Triage:\n")
    
    for text in test_cases:
        print("-" * 60)
        result = engine.process(text)
        
        print(f"📞 Input: \"{text[:50]}...\"")
        print(f"\n   {result['summary']['headline']}")
        print(f"   Category: {result['classification']['category'].upper()}")
        print(f"   Severity: {result['routing']['severity_level']} - {result['routing']['severity_label']}")
        print(f"   {result['summary']['icons']} {result['summary']['action']}")
        print(f"   ⏱️  {result['summary']['response_time']}")
        print(f"   📋 Triage ID: {result['triage_id']}")
        print()
    
    print("=" * 60)
    print("✅ Triage engine ready!")
