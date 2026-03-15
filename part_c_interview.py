import numpy as np
import time

data = np.random.randint(1, 100, (1000, 1000))

start = time.time()
result_loop = []
for i in range(len(data)):
    for j in range(len(data[0])):
        result_loop.append(data[i][j] ** 2 + 2 * data[i][j] + 1)
result_loop = np.array(result_loop).reshape(data.shape)
loop_time = time.time() - start

start = time.time()
result_vec = (data + 1) ** 2
vec_time = time.time() - start

print(f"Loop time:       {loop_time:.4f}s")
print(f"Vectorized time: {vec_time:.4f}s")
print(f"Speedup:         {loop_time / vec_time:.1f}x")
print(f"Results match: {np.allclose(result_loop, result_vec)}")


def k_nearest(data: np.ndarray, point: np.ndarray, k: int) -> np.ndarray:
    """Return indices of k closest points to 'point' in 'data'.
    data: (n, 2) array, point: (2,) array, k: int
    Must use vectorized distance calculation + argsort."""
    distances = np.sqrt(((data - point) ** 2).sum(axis=1))
    return np.argsort(distances)[:k]


pts = np.random.rand(10, 2)
query = np.array([0.5, 0.5])
print(f"\nk_nearest indices: {k_nearest(pts, query, 3)}")

data_norm = np.random.randn(100, 5)
means = data_norm.mean(axis=0)
stds = data_norm.std(axis=0)
normalized = (data_norm - means) / stds

print(f"\nNormalized mean (should be ~0): {normalized.mean(axis=0).round(6)}")
print(f"Normalized std  (should be ~1): {normalized.std(axis=0).round(6)}")
