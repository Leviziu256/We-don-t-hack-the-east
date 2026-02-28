"""
cluster.py
K-means clustering based on subject performance (Math, English, Science).
Finds optimal k using Silhouette, Calinski-Harabasz, and Davies-Bouldin indices.
"""

import os
import csv
import random
import math
import numpy as np

OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"
CSV_PATH = os.path.join(OUTPUT_DIR, "ALL_USERS_MASTER.csv")


def load_data():
    """Load and parse data from master CSV."""
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")
    
    data = []
    with open(CSV_PATH, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append({
                'user_id': row['user_id'],
                'child_adult_flag': row['child_adult_flag'],
                'accuracy_percent': float(row['accuracy_percent']),
                'math_accuracy': float(row['math_accuracy']),
                'english_accuracy': float(row['english_accuracy']),
                'science_accuracy': float(row['science_accuracy']),
                'avg_confidence': float(row['avg_confidence'])
            })
    
    return data


def standardize(features):
    """Z-score standardization."""
    means = np.mean(features, axis=0)
    stds = np.std(features, axis=0)
    return (features - means) / (stds + 1e-10)


def euclidean_distance(a, b):
    """Calculate Euclidean distance."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def kmeans(features, k=3, max_iters=100, seed=42):
    """K-means clustering."""
    random.seed(seed)
    n_samples = len(features)
    
    # Random initialization
    centroids = random.sample(features, k)
    labels = [0] * n_samples
    
    for iteration in range(max_iters):
        # Assign points
        labels = []
        for point in features:
            distances = [euclidean_distance(point, c) for c in centroids]
            labels.append(distances.index(min(distances)))
        
        # Update centroids
        new_centroids = []
        for cluster_id in range(k):
            cluster_points = [features[i] for i, l in enumerate(labels) if l == cluster_id]
            if cluster_points:
                new_centroid = np.mean(cluster_points, axis=0).tolist()
            else:
                new_centroid = centroids[cluster_id]
            new_centroids.append(new_centroid)
        
        if new_centroids == centroids:
            break
        centroids = new_centroids
    
    return labels, centroids


def calculate_silhouette(features, labels, k):
    """Silhouette Index: Higher is better."""
    if k <= 1:
        return 0
    
    n = len(features)
    silhouette_scores = []
    
    for i in range(n):
        same_cluster = [j for j in range(n) if labels[j] == labels[i] and j != i]
        if not same_cluster:
            continue
        
        a = np.mean([euclidean_distance(features[i], features[j]) for j in same_cluster])
        
        other_clusters = [c for c in range(k) if c != labels[i]]
        b_values = []
        for c in other_clusters:
            other_points = [features[j] for j in range(n) if labels[j] == c]
            if other_points:
                b_values.append(np.mean([euclidean_distance(features[i], p) for p in other_points]))
        
        b = min(b_values) if b_values else 0
        
        if max(a, b) > 0:
            s = (b - a) / max(a, b)
            silhouette_scores.append(s)
    
    return np.mean(silhouette_scores) if silhouette_scores else 0


def calculate_calinski_harabasz(features, labels, k):
    """Calinski-Harabasz Index: Higher is better."""
    if k <= 1:
        return 0
    
    n = len(features)
    overall_mean = np.mean(features, axis=0)
    
    b_sum = 0
    for c in range(k):
        cluster_points = [features[i] for i, l in enumerate(labels) if l == c]
        if not cluster_points:
            continue
        cluster_mean = np.mean(cluster_points, axis=0)
        n_c = len(cluster_points)
        b_sum += n_c * np.sum((cluster_mean - overall_mean) ** 2)
    
    w_sum = 0
    for c in range(k):
        cluster_points = [features[i] for i, l in enumerate(labels) if l == c]
        if not cluster_points:
            continue
        cluster_mean = np.mean(cluster_points, axis=0)
        for point in cluster_points:
            w_sum += np.sum((point - cluster_mean) ** 2)
    
    if w_sum == 0:
        return 0
    
    return (b_sum / (k - 1)) / (w_sum / (n - k))


def calculate_davies_bouldin(features, labels, k):
    """Davies-Bouldin Index: Lower is better."""
    if k <= 1:
        return float('inf')
    
    n = len(features)
    centroids = []
    intra_dists = []
    
    for c in range(k):
        cluster_points = [features[i] for i, l in enumerate(labels) if l == c]
        if not cluster_points:
            centroids.append([0] * len(features[0]))
            intra_dists.append(0)
            continue
        
        centroid = np.mean(cluster_points, axis=0)
        centroids.append(centroid)
        
        if len(cluster_points) > 1:
            dists = [euclidean_distance(p, centroid) for p in cluster_points]
            intra_dists.append(np.mean(dists))
        else:
            intra_dists.append(0)
    
    db_index = 0
    for i in range(k):
        max_ratio = 0
        for j in range(k):
            if i != j:
                inter_dist = euclidean_distance(centroids[i], centroids[j])
                if inter_dist > 0:
                    ratio = (intra_dists[i] + intra_dists[j]) / inter_dist
                    max_ratio = max(max_ratio, ratio)
        db_index += max_ratio
    
    return db_index / k


def find_best_k(features, k_range=range(1, 10)):
    """Test k from 1 to 9, return best k using validation indices."""
    print(f"\n{'='*70}")
    print("K-SELECTION ANALYSIS (k=1 to 9) - Based on Math, English, Science")
    print(f"{'='*70}")
    print(f"{'k':>3} | {'Silhouette':>12} | {'Calinski-Harabasz':>18} | {'Davies-Bouldin':>15}")
    print("-" * 70)
    
    results = []
    
    for k in k_range:
        labels, centroids = kmeans(features, k=k)
        
        sil = calculate_silhouette(features, labels, k)
        ch = calculate_calinski_harabasz(features, labels, k)
        db = calculate_davies_bouldin(features, labels, k)
        
        results.append({
            'k': k,
            'labels': labels,
            'centroids': centroids,
            'silhouette': sil,
            'calinski_harabasz': ch,
            'davies_bouldin': db
        })
        
        sil_str = f"{sil:.3f}" if k > 1 else "N/A"
        ch_str = f"{ch:.1f}" if k > 1 else "N/A"
        db_str = f"{db:.3f}" if k > 1 else "N/A"
        
        marker = ""
        print(f"{k:>3} | {sil_str:>12} | {ch_str:>18} | {db_str:>15} {marker}")
    
    # Determine best k for each metric
    valid_results = [r for r in results if r['k'] > 1]
    
    best_sil = max(valid_results, key=lambda x: x['silhouette'])
    best_ch = max(valid_results, key=lambda x: x['calinski_harabasz'])
    best_db = min(valid_results, key=lambda x: x['davies_bouldin'])
    
    print(f"\n{'='*70}")
    print("BEST K BY METRIC:")
    print(f"  Silhouette Index (max):      k = {best_sil['k']} (score: {best_sil['silhouette']:.3f})")
    print(f"  Calinski-Harabasz (max):     k = {best_ch['k']} (score: {best_ch['calinski_harabasz']:.1f})")
    print(f"  Davies-Bouldin (min):        k = {best_db['k']} (score: {best_db['davies_bouldin']:.3f})")
    
    # Voting system
    votes = [best_sil['k'], best_ch['k'], best_db['k']]
    best_k = max(set(votes), key=votes.count)
    
    # Handle ties - prefer middle value
    if votes.count(best_sil['k']) == votes.count(best_ch['k']) == votes.count(best_db['k']):
        best_k = sorted(votes)[1]  # Median
    
    print(f"\n>>> RECOMMENDED K: {best_k} (by majority vote)")
    print(f"{'='*70}")
    
    return [r for r in results if r['k'] == best_k][0], results


def analyze_subject_clusters(data, labels, features):
    """Analyze clusters based on subject performance profiles."""
    n_clusters = len(set(labels))
    
    print(f"\n{'='*60}")
    print(f"SUBJECT-BASED CLUSTER ANALYSIS (k={n_clusters})")
    print(f"{'='*60}")
    
    for cluster_id in range(n_clusters):
        cluster_indices = [i for i, l in enumerate(labels) if l == cluster_id]
        cluster_size = len(cluster_indices)
        members = [data[i] for i in cluster_indices]
        
        # Subject averages
        math_avg = np.mean([m['math_accuracy'] for m in members])
        english_avg = np.mean([m['english_accuracy'] for m in members])
        science_avg = np.mean([m['science_accuracy'] for m in members])
        overall_avg = np.mean([m['accuracy_percent'] for m in members])
        
        # Age distribution
        children = sum(1 for m in members if m['child_adult_flag'] == 'Child')
        adults = cluster_size - children
        
        # Determine cluster profile
        subjects = {'Math': math_avg, 'English': english_avg, 'Science': science_avg}
        best_subject = max(subjects, key=subjects.get)
        worst_subject = min(subjects, key=subjects.get)
        
        print(f"\n--- CLUSTER {cluster_id}: '{best_subject}-Strong' (n={cluster_size}) ---")
        print(f"  Performance Profile:")
        print(f"    Math:    {math_avg:>6.1f}%")
        print(f"    English: {english_avg:>6.1f}%")
        print(f"    Science: {science_avg:>6.1f}%")
        print(f"    Overall: {overall_avg:>6.1f}%")
        print(f"  Demographics: {children} Children, {adults} Adults ({children/cluster_size*100:.0f}% child)")
        print(f"  Characteristic: Strong in {best_subject}, Weak in {worst_subject}")


def save_3d_subject_plot(data, labels, best_k):
    """3D plot of clusters in subject space (Math, English, Science)."""
    try:
        import plotly.graph_objects as go
        import plotly.offline as pyo
        
        fig = go.Figure()
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', 
                 '#DDA0DD', '#98D8C8', '#F7DC6F', '#BB8FCE']
        
        for cluster_id in range(len(set(labels))):
            mask = [l == cluster_id for l in labels]
            x = [data[i]['math_accuracy'] for i, m in enumerate(mask) if m]
            y = [data[i]['english_accuracy'] for i, m in enumerate(mask) if m]
            z = [data[i]['science_accuracy'] for i, m in enumerate(mask) if m]
            
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z,
                mode='markers',
                name=f'Cluster {cluster_id}',
                marker=dict(size=6, color=colors[cluster_id % len(colors)], opacity=0.7),
                text=[f"User {data[i]['user_id']}" for i, m in enumerate(mask) if m]
            ))
        
        fig.update_layout(
            title=f'Subject-Based Clusters (k={best_k})<br>Math vs English vs Science',
            scene=dict(
                xaxis_title='Math Accuracy (%)',
                yaxis_title='English Accuracy (%)',
                zaxis_title='Science Accuracy (%)',
                xaxis=dict(range=[0, 100]),
                yaxis=dict(range=[0, 100]),
                zaxis=dict(range=[0, 100])
            ),
            width=900, height=700
        )
        
        plot_path = os.path.join(OUTPUT_DIR, "cluster_subjects_3d.html")
        pyo.plot(fig, filename=plot_path, auto_open=False)
        print(f"\n📊 3D Subject Plot saved: {plot_path}")
        
    except ImportError:
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')
            colors = ['red', 'green', 'blue', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive']
            
            for cluster_id in range(len(set(labels))):
                mask = [l == cluster_id for l in labels]
                x = [data[i]['math_accuracy'] for i, m in enumerate(mask) if m]
                y = [data[i]['english_accuracy'] for i, m in enumerate(mask) if m]
                z = [data[i]['science_accuracy'] for i, m in enumerate(mask) if m]
                ax.scatter(x, y, z, c=colors[cluster_id % len(colors)], 
                          label=f'Cluster {cluster_id}', alpha=0.6, s=40)
            
            ax.set_xlabel('Math Accuracy (%)')
            ax.set_ylabel('English Accuracy (%)')
            ax.set_zlabel('Science Accuracy (%)')
            ax.set_title(f'Subject-Based Clusters (k={best_k})')
            ax.set_xlim(0, 100)
            ax.set_ylim(0, 100)
            ax.set_zlim(0, 100)
            ax.legend()
            
            plot_path = os.path.join(OUTPUT_DIR, "cluster_subjects_3d.png")
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            print(f"\n📊 3D Subject Plot saved: {plot_path}")
            plt.close()
        except ImportError:
            print("\n⚠️  No plotting library available.")


def save_results(data, labels, all_results):
    """Save clustered data and metrics."""
    # Save CSV with cluster assignments
    output_path = os.path.join(OUTPUT_DIR, "ALL_USERS_CLUSTERED.csv")
    
    with open(CSV_PATH, 'r', newline='', encoding='utf-8') as f_in:
        reader = csv.DictReader(f_in)
        fieldnames = reader.fieldnames + ['cluster_id', 'cluster_profile']
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f_out:
            writer = csv.DictWriter(f_out, fieldnames=fieldnames)
            writer.writeheader()
            
            for i, row in enumerate(reader):
                row['cluster_id'] = labels[i]
                # Add simple profile label
                cluster_indices = [j for j, l in enumerate(labels) if l == labels[i]]
                members = [data[j] for j in cluster_indices]
                subjects = {
                    'Math': np.mean([m['math_accuracy'] for m in members]),
                    'English': np.mean([m['english_accuracy'] for m in members]),
                    'Science': np.mean([m['science_accuracy'] for m in members])
                }
                best = max(subjects, key=subjects.get)
                row['cluster_profile'] = f"{best}-Strong"
                writer.writerow(row)
    
    print(f"💾 Clustered data saved: {output_path}")
    
    # Save metrics summary
    metrics_path = os.path.join(OUTPUT_DIR, "cluster_metrics.txt")
    with open(metrics_path, 'w') as f:
        f.write("K-MEANS CLUSTERING METRICS (Subject-Based)\n")
        f.write("=" * 60 + "\n\n")
        f.write("K-Selection Results (k=1 to 9):\n")
        f.write(f"{'k':>3} | {'Silhouette':>12} | {'Calinski-Harabasz':>18} | {'Davies-Bouldin':>15}\n")
        f.write("-" * 60 + "\n")
        
        for r in all_results:
            sil_str = f"{r['silhouette']:.3f}" if r['k'] > 1 else "N/A"
            ch_str = f"{r['calinski_harabasz']:.1f}" if r['k'] > 1 else "N/A"
            db_str = f"{r['davies_bouldin']:.3f}" if r['k'] > 1 else "N/A"
            f.write(f"{r['k']:>3} | {sil_str:>12} | {ch_str:>18} | {db_str:>15}\n")
        
        best_k_result = [r for r in all_results if r['k'] == len(set(labels))][0]
        f.write(f"\n\nSELECTED K: {len(set(labels))}\n")
        f.write(f"Silhouette Index: {best_k_result['silhouette']:.3f}\n")
        f.write(f"Calinski-Harabasz: {best_k_result['calinski_harabasz']:.1f}\n")
        f.write(f"Davies-Bouldin: {best_k_result['davies_bouldin']:.3f}\n")
        f.write(f"\nClustering based on: Math, English, Science scores\n")
    
    print(f"📊 Metrics saved: {metrics_path}")


def main():
    """Main clustering pipeline."""
    print("Loading data...")
    data = load_data()
    print(f"Loaded {len(data)} records")
    
    print("Extracting subject features (Math, English, Science)...")
    # Only use subject scores for clustering
    subject_features = np.array([
        [d['math_accuracy'], d['english_accuracy'], d['science_accuracy']]
        for d in data
    ])
    
    print("Standardizing features...")
    scaled_features = standardize(subject_features)
    
    print("Finding optimal k (1-9)...")
    best_result, all_results = find_best_k(scaled_features.tolist())
    
    labels = best_result['labels']
    k = best_result['k']
    
    print("Analyzing subject-based clusters...")
    analyze_subject_clusters(data, labels, subject_features)
    
    print("Creating 3D subject visualization...")
    save_3d_subject_plot(data, labels, k)
    
    print("Saving results...")
    save_results(data, labels, all_results)
    
    print(f"\n✅ Subject-based clustering complete with k={k}!")


if __name__ == "__main__":
    main()