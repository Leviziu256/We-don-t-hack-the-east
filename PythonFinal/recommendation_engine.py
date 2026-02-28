"""
video_synthetic.py
Generates 100 videos × k clusters = 100*k entries.
Each video has a UNIQUE index per cluster based on that cluster's derivative.
"""

import os
import csv
import random
import numpy as np

OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"


def load_cluster_data():
    """Load k from clustered CSV."""
    csv_path = os.path.join(OUTPUT_DIR, "ALL_USERS_CLUSTERED.csv")
    
    with open(csv_path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    cluster_ids = [int(r['cluster_id']) for r in rows]
    k = max(cluster_ids) + 1
    
    cluster_sizes = {}
    for i in range(k):
        cluster_sizes[i] = sum(1 for r in rows if int(r['cluster_id']) == i)
    
    return k, cluster_sizes


def generate_cluster_derivatives(k):
    """Generate UNIQUE derivative for EACH cluster."""
    derivatives = {}
    for cluster_id in range(k):
        derivatives[cluster_id] = {
            'math': round(random.uniform(-0.5, 0.8), 3),
            'english': round(random.uniform(-0.5, 0.8), 3),
            'science': round(random.uniform(-0.5, 0.8), 3)
        }
    return derivatives


def generate_base_videos():
    """Generate 100 base video templates (33 Math, 33 English, 34 Science)."""
    videos = []
    subjects = (['Math'] * 33) + (['English'] * 33) + (['Science'] * 34)
    
    for i, subject in enumerate(subjects, start=1):
        videos.append({
            'video_id': f"{subject}-{i:03d}",
            'subject': subject
        })
    
    return videos


def calculate_cluster_indices(base_videos, k, derivatives):
    """
    For EACH of the 100 videos, calculate a UNIQUE index for EACH cluster.
    Result: 100 × k entries.
    """
    all_entries = []
    
    for video in base_videos:
        subject = video['subject'].lower()
        
        # Calculate index for EACH cluster
        for cluster_id in range(k):
            deriv = derivatives[cluster_id][subject]
            
            # Index formula
            index_score = 50 + (deriv * 30) + random.uniform(-2, 2)
            index_score = max(0, min(100, round(index_score, 2)))
            
            all_entries.append({
                'base_video_id': video['video_id'],
                'subject': video['subject'],
                'cluster_id': cluster_id,
                'cluster_specific_index': index_score,
                'derivative_used': deriv
            })
    
    return all_entries


def rank_per_cluster(all_entries, k):
    """Rank videos WITHIN each cluster separately."""
    for cluster_id in range(k):
        # Get all entries for this cluster
        cluster_entries = [e for e in all_entries if e['cluster_id'] == cluster_id]
        
        # Sort by index descending
        cluster_entries.sort(key=lambda x: x['cluster_specific_index'], reverse=True)
        
        # Assign ranks
        for rank, entry in enumerate(cluster_entries, start=1):
            entry['cluster_rank'] = rank
    
    return all_entries


def save_csv(all_entries, k, derivatives, cluster_sizes):
    """Save all entries: 100 videos × k clusters."""
    csv_path = os.path.join(OUTPUT_DIR, "SYNTHETIC_VIDEOS_ALL_CLUSTERS.csv")
    
    # Sort by cluster_id, then by rank
    all_entries.sort(key=lambda x: (x['cluster_id'], x['cluster_rank']))
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['base_video_id', 'subject', 'cluster_id', 'cluster_rank',
                     'cluster_specific_index', 'cluster_derivative', 'cluster_size']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for e in all_entries:
            writer.writerow({
                'base_video_id': e['base_video_id'],
                'subject': e['subject'],
                'cluster_id': e['cluster_id'],
                'cluster_rank': e['cluster_rank'],
                'cluster_specific_index': e['cluster_specific_index'],
                'cluster_derivative': e['derivative_used'],
                'cluster_size': cluster_sizes[e['cluster_id']]
            })
    
    return csv_path


def print_summary(all_entries, k, derivatives, cluster_sizes):
    """Print summary: 100 videos × k clusters."""
    total = len(all_entries)
    per_cluster = total // k
    
    print(f"\n{'='*70}")
    print(f"100 VIDEOS × {k} CLUSTERS = {total} TOTAL ENTRIES")
    print(f"{'='*70}")
    
    print(f"\nCluster-specific derivatives:")
    for i in range(k):
        d = derivatives[i]
        print(f"  Cluster {i}: Math={d['math']:+.3f}, English={d['english']:+.3f}, Science={d['science']:+.3f}")
    
    print(f"\nPer-cluster rankings (showing top 5 per cluster):")
    for i in range(k):
        cluster_entries = [e for e in all_entries if e['cluster_id'] == i]
        cluster_entries.sort(key=lambda x: x['cluster_specific_index'], reverse=True)
        
        print(f"\n  CLUSTER {i} ({cluster_sizes[i]} students, {per_cluster} videos):")
        for e in cluster_entries[:5]:
            print(f"    Rank {e['cluster_rank']:3d}: {e['base_video_id']} "
                  f"Index={e['cluster_specific_index']:6.2f} (deriv={e['derivative_used']:+.3f})")
        
        # Stats
        scores = [e['cluster_specific_index'] for e in cluster_entries]
        print(f"    Index range: {min(scores):.2f} - {max(scores):.2f}, "
              f"Mean: {np.mean(scores):.2f}")
    
    # Show same video across clusters
    sample_video = all_entries[0]['base_video_id']
    print(f"\nExample: Same video '{sample_video}' across all clusters:")
    for e in all_entries:
        if e['base_video_id'] == sample_video:
            print(f"  Cluster {e['cluster_id']}: Index={e['cluster_specific_index']:.2f} "
                  f"(deriv={e['derivative_used']:+.3f})")


def main():
    """Main pipeline."""
    print("Loading cluster data...")
    k, cluster_sizes = load_cluster_data()
    print(f"Detected k={k} clusters")
    print(f"Will generate: 100 videos × {k} clusters = {100*k} total entries")
    
    print("\nGenerating cluster-specific derivatives...")
    derivatives = generate_cluster_derivatives(k)
    
    print("\nGenerating 100 base video templates...")
    base_videos = generate_base_videos()
    
    print(f"\nCalculating per-cluster indices for all videos...")
    all_entries = calculate_cluster_indices(base_videos, k, derivatives)
    
    print("Ranking videos within each cluster...")
    all_entries = rank_per_cluster(all_entries, k)
    
    print("Saving to CSV...")
    csv_path = save_csv(all_entries, k, derivatives, cluster_sizes)
    
    print_summary(all_entries, k, derivatives, cluster_sizes)
    print(f"\n✅ Saved {len(all_entries)} entries to: {csv_path}")


if __name__ == "__main__":
    main()