"""
synthetic_data_generation.py
Generates synthetic user data with realistic probability distributions.
"""

import csv
import random
import math
from datetime import datetime, timedelta
import os

# Configuration
OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"
NUM_RECORDS = 1000

# Age distribution: Child 70%, Teen 20%, Adult 9%, Senior 1%
AGE_CLASSES = ["Child (0-12)", "Teen (13-20)", "Adult (21-44)", "Senior (45+)"]
AGE_WEIGHTS = [0.70, 0.20, 0.09, 0.01]


def random_timestamp():
    """Random datetime within last 30 days."""
    delta = timedelta(
        days=random.randint(0, 30),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59)
    )
    return (datetime.now() - delta).strftime("%Y-%m-%d %H:%M:%S")


def normal_distribution(mean, std_dev, min_val, max_val):
    """Generate normally distributed value within bounds."""
    while True:
        value = random.gauss(mean, std_dev)
        if min_val <= value <= max_val:
            return value


def get_category_performance(age_class):
    """
    Generate per-category scores using normal distributions.
    Modified to increase variation (larger standard deviations).
    """
    # Base performance by age
    if "Child" in age_class:
        base_mean = 65
    elif "Teen" in age_class:
        base_mean = 75
    elif "Adult" in age_class:
        base_mean = 70
    else:  # Senior
        base_mean = 60
    
    # Increased standard deviations for more variation
    math_score = normal_distribution(base_mean - 5, 20, 0, 100)      # was 15
    english_score = normal_distribution(base_mean, 18, 0, 100)       # was 12
    if "Teen" in age_class or "Adult" in age_class:
        science_score = normal_distribution(base_mean + 3, 20, 0, 100)   # was 14
    else:
        science_score = normal_distribution(base_mean - 3, 20, 0, 100)   # was 15
    
    return math_score, english_score, science_score


def score_to_correct(score, total_questions=10):
    """Convert percentage score to number of correct answers."""
    correct = int(round((score / 100) * total_questions))
    return max(0, min(total_questions, correct))


def weighted_choice(choices, weights):
    """Select item based on weights."""
    return random.choices(choices, weights=weights, k=1)[0]


def generate_record(user_id):
    """Generate one synthetic user record."""
    
    # Age class with weighted probability (70% child, 20% teen, 9% adult, 1% senior)
    age_class = weighted_choice(AGE_CLASSES, AGE_WEIGHTS)
    child_adult = "Child" if age_class in ["Child (0-12)", "Teen (13-20)"] else "Adult"
    
    # Vision: ALL live, ALL 3 samples
    vision_mode = "live"
    vision_samples = 3
    
    # Confidence: normal distribution, mean ~0.9, min 0.5, max 1.0
    avg_conf = round(normal_distribution(0.90, 0.12, 0.5, 1.0), 3)
    
    # Academic performance using normal distributions
    math_score, english_score, science_score = get_category_performance(age_class)
    
    # Convert scores to correct answers (out of 10 each)
    math_correct = score_to_correct(math_score)
    english_correct = score_to_correct(english_score)
    science_correct = score_to_correct(science_score)
    
    academic_correct = math_correct + english_correct + science_correct
    academic_total = 30
    accuracy = round((academic_correct / academic_total) * 100, 1)
    
    # Per-category accuracies
    math_acc = round((math_correct / 10) * 100, 1)
    english_acc = round((english_correct / 10) * 100, 1)
    science_acc = round((science_correct / 10) * 100, 1)
    
    # Performance tier
    if accuracy >= 80:
        tier = "High"
    elif accuracy >= 60:
        tier = "Medium"
    else:
        tier = "Low"
    
    return {
        "user_id": user_id,
        "timestamp": random_timestamp(),
        "vision_mode": vision_mode,
        "vision_samples": vision_samples,
        "dominant_age_class": age_class,
        "child_adult_flag": child_adult,
        "avg_confidence": avg_conf,
        "academic_total": academic_total,
        "academic_correct": academic_correct,
        "accuracy_percent": accuracy,
        "math_accuracy": math_acc,
        "english_accuracy": english_acc,
        "science_accuracy": science_acc,
        "performance_tier": tier,
        "vision_file": f"{OUTPUT_DIR}\\user_{user_id}_vision.csv",
        "academic_file": f"{OUTPUT_DIR}\\user_{user_id}_academic.txt"
    }


def get_starting_id():
    """Find next available user_id from existing CSV."""
    csv_path = os.path.join(OUTPUT_DIR, "ALL_USERS_MASTER.csv")
    
    if not os.path.exists(csv_path):
        return 100000
    
    try:
        with open(csv_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            ids = [int(row['user_id']) for row in reader if row['user_id'].isdigit()]
            return max(ids) + 1 if ids else 100000
    except:
        return 100000


def print_distribution_stats(records):
    """Print statistics to verify distributions."""
    age_counts = {"Child (0-12)": 0, "Teen (13-20)": 0, "Adult (21-44)": 0, "Senior (45+)": 0}
    tier_counts = {"Low": 0, "Medium": 0, "High": 0}
    confidences = []
    accuracies = []
    
    for r in records:
        age_counts[r["dominant_age_class"]] += 1
        tier_counts[r["performance_tier"]] += 1
        confidences.append(r["avg_confidence"])
        accuracies.append(r["accuracy_percent"])
    
    print("\n--- DISTRIBUTION STATS ---")
    print("Age Distribution:")
    total = len(records)
    for age, count in age_counts.items():
        pct = (count / total) * 100
        target = AGE_WEIGHTS[["Child (0-12)", "Teen (13-20)", "Adult (21-44)", "Senior (45+)"].index(age)] * 100
        print(f"  {age}: {count} ({pct:.1f}%) [target: {target:.0f}%]")
    
    print(f"\nVision Mode: ALL live")
    print(f"Vision Samples: ALL 3")
    
    avg_conf = sum(confidences) / len(confidences)
    min_conf = min(confidences)
    max_conf = max(confidences)
    print(f"\nConfidence: mean={avg_conf:.3f}, min={min_conf:.3f}, max={max_conf:.3f}")
    
    print(f"\nPerformance Tiers:")
    for tier, count in tier_counts.items():
        pct = (count / total) * 100
        print(f"  {tier}: {count} ({pct:.1f}%)")
    
    avg_acc = sum(accuracies) / len(accuracies)
    print(f"\nOverall Accuracy: {avg_acc:.1f}%")


def main():
    """Generate and append synthetic records."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    csv_path = os.path.join(OUTPUT_DIR, "ALL_USERS_MASTER.csv")
    start_id = get_starting_id()
    
    # Generate records
    records = [generate_record(start_id + i) for i in range(NUM_RECORDS)]
    
    # Print distribution verification
    print_distribution_stats(records)
    
    # Check if file exists for header
    file_exists = os.path.exists(csv_path)
    
    # Write to CSV
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        if not file_exists:
            writer.writeheader()
        writer.writerows(records)
    
    print(f"\n✅ Added {NUM_RECORDS} synthetic records")
    print(f"   User IDs: {start_id} to {start_id + NUM_RECORDS - 1}")
    print(f"   File: {csv_path}")


if __name__ == "__main__":
    main()