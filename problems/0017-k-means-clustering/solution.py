import numpy as np

def dist(point1, point2):
    n = len(point1)
    result = 0
    for i in range(0, n):
        result += (point1[i] - point2[i]) ** 2
    result = np.sqrt(result)
    return result

def closest_centroid(point, centroids):
    # Assume centroids is not empty.
    result = centroids[0]
    distance = dist(point, result)
    for centroid in centroids[1:]:
        curr_dist = dist(point, centroid)
        if curr_dist < distance:
            result = centroid
            distance = curr_dist
    return result

def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    # Your code here
    centroids = initial_centroids
    for i in range(0, max_iterations):
        centroid_to_cluster = {}
        for centroid in centroids:
            centroid_to_cluster[centroid] = []
        for point in points:
            centroid_to_cluster[
                closest_centroid(point, centroids)
            ].append(point)
        centroids = []
        for cluster in list(centroid_to_cluster.values()):
            centroids.append(
                tuple(np.mean(np.array(cluster), axis=0))
            )
    final_centroids = [
        tuple(float(v) for v in centroid) 
        for centroid in centroids
    ]
    return final_centroids