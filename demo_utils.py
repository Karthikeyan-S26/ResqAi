"""
RAPID-100 Sample Data & Demo Utilities
======================================
Utility functions for demos and testing.
"""

import random
from pathlib import Path

# Sample emergency scenarios for quick testing
QUICK_TEST_SAMPLES = {
    "critical_medical": {
        "text": "My father just collapsed! He's not breathing and turning blue! I think it's a heart attack! Please send ambulance immediately!",
        "expected": {"category": "medical", "severity": 5}
    },
    "severe_fire": {
        "text": "FIRE! The apartment building at 42 Main Street is on fire! Flames on third floor! People might be trapped inside!",
        "expected": {"category": "fire", "severity": 5}
    },
    "accident_bleeding": {
        "text": "There's been a terrible accident on Highway 1! A truck hit a motorcycle! The rider is bleeding heavily and seems unconscious!",
        "expected": {"category": "accident", "severity": 4}
    },
    "crime_robbery": {
        "text": "Someone with a knife is breaking into my neighbor's house right now! I can see them through the window! Please send police!",
        "expected": {"category": "crime", "severity": 4}
    },
    "tamil_medical": {
        "text": "En amma mayangi vizhundhanga! Sugar patient, romba tired aayiduchanga. Moochu vida kashtama irukku. Ambulance anuppunga please!",
        "expected": {"category": "medical", "severity": 4}
    },
    "tamil_accident": {
        "text": "Periya accident! MG Road la lorry car adichidichu! Ratham adhigama varudhu, aal anakkamillama irukaan. Avasaram!",
        "expected": {"category": "accident", "severity": 4}
    },
    "minor_fire": {
        "text": "There was a small kitchen fire but I put it out. Just some smoke now. Thought I should report it just in case.",
        "expected": {"category": "fire", "severity": 2}
    },
    "noisy_emergency": {
        "text": "[background noise] hello? Can you hear me? [static] There's been an accident... [muffled] someone's hurt badly... [noise] please come quickly!",
        "expected": {"category": "accident", "severity": 3}
    }
}

def get_random_sample():
    """Get a random test sample."""
    key = random.choice(list(QUICK_TEST_SAMPLES.keys()))
    return {
        "name": key,
        **QUICK_TEST_SAMPLES[key]
    }

def get_all_samples():
    """Get all test samples."""
    return [{"name": k, **v} for k, v in QUICK_TEST_SAMPLES.items()]

def print_sample_menu():
    """Print menu of available samples."""
    print("\n📋 Available Test Samples:")
    print("-" * 50)
    for i, (key, sample) in enumerate(QUICK_TEST_SAMPLES.items(), 1):
        text_preview = sample["text"][:50] + "..."
        print(f"  {i}. {key}")
        print(f"     \"{text_preview}\"")
        print(f"     Expected: {sample['expected']['category'].upper()} | Severity: {sample['expected']['severity']}")
        print()

# Demo utility functions
def create_demo_scenario():
    """Generate a random realistic emergency scenario for demo."""
    scenarios = [
        {
            "caller": "distressed woman",
            "background": "crying, traffic sounds",
            "text": "Please help! My husband just had a car accident! He's bleeding from the head and not responding! We're on Anna Nagar Main Road near the signal!",
            "context": "Road accident with head injury"
        },
        {
            "caller": "panicked young man",
            "background": "fire alarm, shouting",
            "text": "Fire! Fire in our apartment! Kitchen caught fire and it's spreading! My grandmother is inside, she can't walk! Second floor, Lotus Apartments, T Nagar!",
            "context": "House fire with elderly trapped"
        },
        {
            "caller": "scared child",
            "background": "quiet, slight crying",
            "text": "My mommy fell down and she's not waking up... there's blood... I'm scared... please help us... we're at house number 24, Park Street...",
            "context": "Medical emergency, child caller"
        },
        {
            "caller": "shop owner",
            "background": "commotion, glass breaking",
            "text": "Robbery! Three men with weapons in my shop! They're taking everything! Venus Jewellers, Commercial Street! They have knives! Please send police now!",
            "context": "Armed robbery in progress"
        }
    ]
    return random.choice(scenarios)

if __name__ == "__main__":
    print("🚨 RAPID-100 Demo Utilities")
    print("=" * 50)
    
    print_sample_menu()
    
    print("\n🎲 Random Demo Scenario:")
    print("-" * 50)
    demo = create_demo_scenario()
    print(f"  Caller: {demo['caller']}")
    print(f"  Background: {demo['background']}")
    print(f"  Context: {demo['context']}")
    print(f"\n  Transcript:")
    print(f"  \"{demo['text']}\"")
    
    print("\n✅ Copy any text above to test in the dashboard!")
