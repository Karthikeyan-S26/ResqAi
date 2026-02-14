"""
RAPID-100 Dataset Generator
===========================
Generates synthetic emergency call transcripts for training the NLP classifier.
Includes English and Tamil (transliterated) phrases for realistic Indian emergency scenarios.
"""

import random
import csv
import json
from pathlib import Path

# Output paths
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ============================================================================
# EMERGENCY CALL TEMPLATES
# ============================================================================

ACCIDENT_TEMPLATES = [
    "There's been a car accident on {location}. {severity_desc}",
    "Major collision between a {vehicle1} and {vehicle2} near {location}",
    "Please send help! A {vehicle1} has overturned on {location}",
    "Accident reported! Vehicle crashed into {object} at {location}",
    "Hit and run case on {location}. {victim_desc}",
    "A bike rider got hit by a {vehicle1} near {location}",
    "Bus accident on {location}! {passenger_desc}",
    "Multiple vehicle pile up on {location}. Need ambulance immediately",
    "Truck lost control and hit {object} on {location}",
    "Auto rickshaw accident near {location}. Driver is {condition}",
    # Tamil mixed
    "Yenakku help vendum! Car accident aayidichu {location} la",
    "Vandi ottu poyidichu {location}. Avasaram vaa",
    "Big accident boss, {vehicle1} adichidichu {location} pakkam",
    "Bike aal keezhe vizhundhutan near {location}",
    "Lorry palanam adichidichu {location} main road la",
]

MEDICAL_TEMPLATES = [
    "My {relation} is having a heart attack! Please send ambulance",
    "Someone collapsed at {location}. They are {condition}",
    "Emergency! {relation} is not breathing properly",
    "Need ambulance urgently! {relation} is having severe chest pain",
    "A person fainted at {location}. They seem {condition}",
    "Pregnant woman in labor at {location}! Need immediate help",
    "Someone is choking at {location}. Please hurry",
    "Diabetic emergency! {relation} sugar level dropped suddenly",
    "Old person fell down at {location}. {injury_desc}",
    "Severe allergic reaction! {relation}'s face swelling up",
    "Someone overdosed at {location}. They are {condition}",
    "Child having seizures at {location}! Please hurry",
    "Stroke symptoms! {relation}'s face drooping, can't speak properly",
    # Tamil mixed  
    "En {relation} ku heart attack varudhu. Ambulance anuppunga",
    "Oru aal mayangi vizhundhaan {location} la",
    "Avasarm! {relation} ku moochu vidamudiyala",
    "Vayiru vali romba adhigam. Hospital poganum urgent",
    "Sugar patient, en {relation} mayangiduchu",
    "Prasava vali! {location} la pregnant lady irukanga",
    "Ratham nilkala, kaayam perisu. Help pannunga",
]

FIRE_TEMPLATES = [
    "Fire! Fire at {location}! The building is burning",
    "There's a huge fire at {building_type}. Please send fire brigade",
    "Smoke coming from {building_type} at {location}",
    "Gas leak and fire at {location}. People trapped inside",
    "Electrical fire started in {building_type}. Spreading fast",
    "Kitchen fire got out of control at {location}",
    "Forest fire spreading towards {location}. Need help",
    "Factory fire at {location}! Workers might be trapped",
    "Short circuit caused fire in {building_type}",
    "Fire in parking lot at {location}. Vehicles burning",
    # Tamil mixed
    "Thee! Thee pudichiruchu {location} la",
    "Building full puhai varudhu. Yaaravathu ullae irukaanga",
    "Gas cylinder vedichidichu {location} la. Fire brigade anuppunga",
    "Current short aagidichu, thee padichu viruchu",
    "Periya thee {building_type} la. Avasaram vanga",
    "Kitchen la thee pudichiruchu. Help pannunga",
]

CRIME_TEMPLATES = [
    "Someone is breaking into my {location_type}! Please send police",
    "There's a robbery happening at {location}",
    "I'm being followed by {suspicious_desc}. I'm scared",
    "Fight broke out at {location}. People have weapons",
    "Someone stole my {stolen_item} at {location}",
    "Domestic violence at {location}. Someone is getting hurt",
    "Suspicious person with {weapon} seen near {location}",
    "Chain snatching happened at {location}. Thief ran towards {direction}",
    "Someone threatened me with a {weapon}",
    "Group of people attacking a person at {location}",
    "Break in at {location_type}. Intruders still inside",
    "Kidnapping attempt! A {vehicle1} tried to take a child near {location}",
    # Tamil mixed
    "Thirudan en {location_type} la nuzhaindhurukkaan! Police anuppunga",
    "Adichu kondirukaanga {location} la. Bayama irukku",
    "En {stolen_item} thirudipotaan {location} la",
    "Suspicious aal irukaan bayama irukku. Knife vachirukaan",
    "Kudumba sanda nadakudhu. Yaaravathu adikuranga",
    "Chain pudungipotan {location} pakkam",
]

# ============================================================================
# FILL-IN VALUES
# ============================================================================

LOCATIONS = [
    "MG Road", "Anna Nagar", "T Nagar", "Brigade Road", "Koramangala",
    "Bandra West", "Andheri", "Connaught Place", "Karol Bagh", "Lajpat Nagar",
    "Salt Lake", "Park Street", "Jubilee Hills", "Banjara Hills", "Gachibowli",
    "main market", "bus stand", "railway station", "near signal", "highway",
    "school road", "hospital road", "temple street", "mosque area", "church road"
]

VEHICLES = ["car", "bike", "auto", "bus", "truck", "lorry", "van", "scooter", "tempo"]
OBJECTS = ["divider", "tree", "pole", "wall", "shop", "footpath", "barricade"]
RELATIONS = ["father", "mother", "husband", "wife", "grandfather", "grandmother", 
             "son", "daughter", "friend", "neighbor", "colleague", "appa", "amma"]
CONDITIONS = ["unconscious", "bleeding heavily", "not moving", "crying in pain", 
              "very weak", "critical", "responsive but hurt"]
BUILDING_TYPES = ["apartment", "shop", "factory", "warehouse", "office building",
                  "mall", "hospital", "school", "restaurant", "godown"]
LOCATION_TYPES = ["house", "shop", "office", "apartment", "car"]
STOLEN_ITEMS = ["phone", "wallet", "bag", "chain", "bike", "laptop", "purse"]
WEAPONS = ["knife", "rod", "gun", "stick", "blade"]
DIRECTIONS = ["north", "south", "east", "west", "main road", "back alley"]
SUSPICIOUS_DESC = ["two men on a bike", "a stranger", "unknown person", "group of people"]

# ============================================================================
# SEVERITY AND NOISE ADDITIONS
# ============================================================================

SEVERITY_ADDITIONS = {
    5: [" They might die!", " It's very critical!", " Multiple casualties!",
        " Saavu vandhurum!", " Very serious, come fast!"],
    4: [" Bleeding heavily!", " Severe situation!", " Need immediate help!",
        " Romba mosam!", " Very urgent!"],
    3: [" Please hurry!", " Injured!", " Need help!", " Kaayam aayidichu!"],
    2: [" Seems minor but need assistance.", " konjam paaru.", " Not too serious."],
    1: [" Just checking.", " Can you advise?", " Onnum illa, but concerned."]
}

NOISE_ADDITIONS = [
    "[background noise]", "[siren sounds]", "[crying]", "[shouting]",
    "[phone breaking up]", "[wind noise]", "[traffic sounds]", "[crowd noise]",
    "...um...", "...uh...", "please please please", "hello? hello?",
    "[static]", "[muffled]", "[unclear]"
]

# ============================================================================
# DATA GENERATION FUNCTIONS
# ============================================================================

def fill_template(template: str) -> str:
    """Fill in template placeholders with random values."""
    replacements = {
        "{location}": random.choice(LOCATIONS),
        "{vehicle1}": random.choice(VEHICLES),
        "{vehicle2}": random.choice(VEHICLES),
        "{object}": random.choice(OBJECTS),
        "{relation}": random.choice(RELATIONS),
        "{condition}": random.choice(CONDITIONS),
        "{building_type}": random.choice(BUILDING_TYPES),
        "{location_type}": random.choice(LOCATION_TYPES),
        "{stolen_item}": random.choice(STOLEN_ITEMS),
        "{weapon}": random.choice(WEAPONS),
        "{direction}": random.choice(DIRECTIONS),
        "{suspicious_desc}": random.choice(SUSPICIOUS_DESC),
        "{severity_desc}": random.choice(["People are injured", "Someone is hurt badly", 
                                          "Multiple people affected"]),
        "{victim_desc}": random.choice(["Victim is on the road", "Person is injured",
                                        "Someone needs help"]),
        "{passenger_desc}": random.choice(["Passengers injured", "People trapped",
                                           "Many people hurt"]),
        "{injury_desc}": random.choice(["Cannot move", "Bleeding from head",
                                        "Leg might be broken"])
    }
    
    result = template
    for placeholder, value in replacements.items():
        result = result.replace(placeholder, value)
    return result

def add_noise(text: str, noise_level: float = 0.2) -> str:
    """Add realistic noise to simulate real emergency calls."""
    if random.random() < noise_level:
        # Add noise somewhere in the text
        noise = random.choice(NOISE_ADDITIONS)
        position = random.randint(0, len(text))
        text = text[:position] + " " + noise + " " + text[position:]
    return text

def assign_severity(text: str, category: str) -> int:
    """Assign severity based on keywords in the text."""
    text_lower = text.lower()
    
    # Check for critical keywords first
    critical_words = ["dying", "dead", "not breathing", "heart attack", "shooting",
                      "trapped", "explosion", "saavu", "marinam"]
    if any(word in text_lower for word in critical_words):
        return 5
    
    severe_words = ["bleeding", "severe", "urgent", "burning", "spreading", "critical"]
    if any(word in text_lower for word in severe_words):
        return 4
    
    high_words = ["injured", "hurt", "pain", "assault", "crash", "flames"]
    if any(word in text_lower for word in high_words):
        return 3
    
    # Category-based baseline severity
    category_baseline = {
        "accident": 3,
        "medical": 3,
        "fire": 4,
        "crime": 3
    }
    
    return category_baseline.get(category, 2)

def generate_sample(category: str, add_noise_flag: bool = True) -> dict:
    """Generate a single training sample."""
    templates = {
        "accident": ACCIDENT_TEMPLATES,
        "medical": MEDICAL_TEMPLATES,
        "fire": FIRE_TEMPLATES,
        "crime": CRIME_TEMPLATES
    }
    
    template = random.choice(templates[category])
    text = fill_template(template)
    
    # Assign severity
    severity = assign_severity(text, category)
    
    # Possibly add severity description
    if random.random() < 0.3:
        text += random.choice(SEVERITY_ADDITIONS.get(severity, [""]))
    
    # Add noise if requested
    if add_noise_flag and random.random() < 0.4:
        text = add_noise(text)
    
    return {
        "text": text,
        "category": category,
        "severity": severity
    }

def generate_dataset(num_samples_per_category: int = 250, noise_ratio: float = 0.4) -> list:
    """Generate full training dataset."""
    dataset = []
    categories = ["accident", "medical", "fire", "crime"]
    
    for category in categories:
        for i in range(num_samples_per_category):
            add_noise_flag = random.random() < noise_ratio
            sample = generate_sample(category, add_noise_flag)
            dataset.append(sample)
    
    # Shuffle the dataset
    random.shuffle(dataset)
    return dataset

def save_dataset(dataset: list, filename: str = "emergency_calls_dataset"):
    """Save dataset in multiple formats."""
    # Save as CSV
    csv_path = DATA_DIR / f"{filename}.csv"
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['text', 'category', 'severity'])
        writer.writeheader()
        writer.writerows(dataset)
    print(f"✅ Saved CSV dataset: {csv_path}")
    
    # Save as JSON
    json_path = DATA_DIR / f"{filename}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    print(f"✅ Saved JSON dataset: {json_path}")
    
    return csv_path, json_path

def print_statistics(dataset: list):
    """Print dataset statistics."""
    print("\n📊 Dataset Statistics:")
    print("=" * 50)
    print(f"Total samples: {len(dataset)}")
    
    # Category distribution
    categories = {}
    severities = {}
    for sample in dataset:
        cat = sample['category']
        sev = sample['severity']
        categories[cat] = categories.get(cat, 0) + 1
        severities[sev] = severities.get(sev, 0) + 1
    
    print("\n📁 Category Distribution:")
    for cat, count in sorted(categories.items()):
        print(f"  {cat}: {count} samples")
    
    print("\n🚨 Severity Distribution:")
    severity_labels = {1: "Low", 2: "Moderate", 3: "High", 4: "Severe", 5: "Critical"}
    for sev, count in sorted(severities.items()):
        print(f"  {severity_labels[sev]} ({sev}): {count} samples")

def show_sample_entries(dataset: list, n: int = 5):
    """Show sample entries from the dataset."""
    print(f"\n📝 Sample Entries (showing {n}):")
    print("=" * 50)
    for i, sample in enumerate(random.sample(dataset, min(n, len(dataset)))):
        print(f"\n[{i+1}] Category: {sample['category'].upper()} | Severity: {sample['severity']}")
        print(f"    Text: {sample['text'][:100]}...")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("🚨 RAPID-100 Dataset Generator")
    print("=" * 50)
    
    # Generate dataset
    print("\n⏳ Generating synthetic emergency call dataset...")
    dataset = generate_dataset(
        num_samples_per_category=300,  # 300 per category = 1200 total
        noise_ratio=0.4
    )
    
    # Save dataset
    csv_path, json_path = save_dataset(dataset)
    
    # Show statistics
    print_statistics(dataset)
    
    # Show samples
    show_sample_entries(dataset)
    
    print("\n✅ Dataset generation complete!")
    print(f"📂 Files saved in: {DATA_DIR}")
