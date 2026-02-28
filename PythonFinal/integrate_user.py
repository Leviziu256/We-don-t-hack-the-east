"""
integrate_user.py
Integrate a real user's data into synthetic data and determine their cluster.
"""

import os
import csv
import numpy as np
from synthetic_data_generation import generate_record
from cluster_academic import standardize, find_best_k

OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"
MASTER_CSV = os.path.join(OUTPUT_DIR, "ALL_USERS_MASTER.csv")


def get_user_data(user_id):
    """Load a single user's record from the master CSV by user_id."""
    with open(MASTER_CSV, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['user_id'] == str(user_id):
                return {
                    'math': float(row['math_accuracy']),
                    'english': float(row['english_accuracy']),
                    'science': float(row['science_accuracy'])
                }
    return None


def run_integration(user_id, num_synthetic=1000):
    """
    Integrate user with synthetic data and determine cluster.
    Prints the cluster ID the user belongs to.
    """
    print(f"\n--- Running cluster integration for user {user_id} ---")
    user_features = get_user_data(user_id)
    if user_features is None:
        print(f"User {user_id} not found in master CSV.")
        return

    print(f"User scores: Math={user_features['math']:.1f}, "
          f"English={user_features['english']:.1f}, Science={user_features['science']:.1f}")
    print(f"Generating {num_synthetic} synthetic users...")

    synthetic_features = []
    for i in range(num_synthetic):
        synth = generate_record(f"synth_{i}")
        synthetic_features.append([
            synth['math_accuracy'],
            synth['english_accuracy'],
            synth['science_accuracy']
        ])

    combined = [
        [user_features['math'], user_features['english'], user_features['science']]
    ] + synthetic_features
    scaled = standardize(np.array(combined)).tolist()

    print("Running clustering to find best k...")
    # find_best_k returns (best_result, all_results)
    best_result, _ = find_best_k(scaled)
    user_cluster = best_result['labels'][0]

    print("\n" + "=" * 50)
    print(f"✅ User {user_id} belongs to cluster {user_cluster}")
    print("=" * 50)

    # Optional: show cluster sizes
    unique, counts = np.unique(best_result['labels'], return_counts=True)
    print("\nCluster sizes in combined dataset:")
    for c, cnt in zip(unique, counts):
        print(f"  Cluster {c}: {cnt} users")