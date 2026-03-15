import numpy as np

def iqr_replace_outliers(arr: np.ndarray) -> np.ndarray:
    result = arr.copy()
    q1 = np.percentile(result, 25, axis=0)
    q3 = np.percentile(result, 75, axis=0)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    medians = np.median(result, axis=0)
    mask = (result < lower) | (result > upper)
    result[mask] = np.where(mask, medians, result)[mask]
    return result

np.random.seed(42)
test_data = np.random.randn(100, 3)
test_data[0, 0] = 100
test_data[1, 1] = -100
test_data[2, 2] = 200

cleaned = iqr_replace_outliers(test_data)

print("Original col 0 max:", test_data[:, 0].max())
print("Cleaned  col 0 max:", cleaned[:, 0].max())
print("Original col 1 min:", test_data[:, 1].min())
print("Cleaned  col 1 min:", cleaned[:, 1].min())
print("Shapes match:", test_data.shape == cleaned.shape)
