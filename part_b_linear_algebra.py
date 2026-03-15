import numpy as np

A = np.array([[2, 1, 3],
              [4, 5, 6],
              [7, 8, 9]], dtype=float)

det_A = np.linalg.det(A)
print(f"Determinant: {det_A:.4f}")

A_inv = np.linalg.inv(A)
print("Inverse:\n", A_inv)

eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"Eigenvalues: {eigenvalues}")

identity_check = np.allclose(A @ A_inv, np.eye(3))
print(f"A @ A_inv equals Identity: {identity_check}")

coeff = np.array([[2, 3],
                  [4, 1]], dtype=float)
b = np.array([8, 10], dtype=float)

solution = np.linalg.solve(coeff, b)
print(f"\nSolution to linear system: x = {solution[0]:.4f}, y = {solution[1]:.4f}")

print("\nSVD Research:")
print(
    "np.linalg.svd() decomposes a matrix M into U, S, Vt such that M = U @ diag(S) @ Vt. "
    "It is widely used in ML for dimensionality reduction techniques like PCA, where the "
    "singular values tell us how much variance each component captures. It also powers "
    "recommendation systems (collaborative filtering via matrix factorization) and helps "
    "compress and denoise data by keeping only the top-k singular values."
)
