import time
import json
import numpy as np
from numpy.linalg import norm

from utils import evaluate_clustering_result


def cosine(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


def cluster_data(features_file, min_cluster_size, max_iterations):
    import pickle

    print(f'starting clustering images in {features_file}')

    # Load feature vectors from the file
    with open(features_file, 'rb') as f:
        features = pickle.load(f)

    # Check if the structure is a dictionary
    if not isinstance(features, dict):
        raise ValueError("Expected a dictionary of features from the file.")

    keys = list(features.keys())
    features = np.array(list(features.values()))
    n = len(features)

    clusters = {}
    centroids = []
    assignments = [-1] * n

    min_similarity = 0.72

    for iteration in range(max_iterations):
        converged = True

        for i, vector in enumerate(features):
            max_sim = -1
            best_cluster = -1

            # Calculate similarity against all cluster centroids
            for cluster_id, centroid in enumerate(centroids):
                sim = cosine(vector, centroid)
                if sim > max_sim:
                    max_sim = sim
                    best_cluster = cluster_id

            # Decision to assign to an existing cluster or create a new one
            if max_sim > min_similarity:
                if assignments[i] != best_cluster:
                    converged = False
                assignments[i] = best_cluster
                clusters.setdefault(best_cluster, []).append(i)

                # Update cluster centroid
                centroids[best_cluster] = np.mean(features[clusters[best_cluster]], axis=0)
            else:
                # Create a new cluster
                new_cluster_id = len(centroids)
                centroids.append(vector)
                clusters[new_cluster_id] = [i]
                assignments[i] = new_cluster_id
                converged = False

        if converged:
            break

    # Remove clusters smaller than the minimum size
    filtered_clusters = {
        cluster_id: indices
        for cluster_id, indices in clusters.items()
        if len(indices) >= min_cluster_size
    }

    # Convert to the desired format
    cluster2filenames = {
        cluster_id: [keys[idx] for idx in indices]
        for cluster_id, indices in filtered_clusters.items()
    }

    # Handle case where there are no valid clusters
    if not cluster2filenames:
        print("No valid clusters found. Returning empty result.")
        return {}

    return cluster2filenames



if __name__ == '__main__':
    start = time.time()

    with open('config.json', 'r', encoding='utf8') as json_file:
        config = json.load(json_file)

    result = cluster_data(config['features_file'],
                          config['min_cluster_size'],
                          config['max_iterations'])

    evaluation_scores = evaluate_clustering_result(config['labels_file'], result)  # implemented
    
    print(f'total time: {round(time.time()-start, 0)} sec')
