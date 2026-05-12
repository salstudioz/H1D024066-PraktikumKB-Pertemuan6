# Import library
import numpy as np
import Backpropagation as b

# Inisialisasi input dan target (bipolar)
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[-1], [1], [1], [-1]])

print("=" * 50)
print("  Masalah XOR dengan Backpropagation")
print("=" * 50)
print(f"Input  :\n{X}")
print(f"Target :\n{t}")
print(f"Learning rate : 0.3")
print(f"Max Epoch     : 1000")
print(f"Target Error  : 0.001")
print()

# Pemanggilan model Backpropagation
model = b.Backpropagation(alpha=0.3, epoch=1000, target_error=0.001)
model.fit(X, t)

print("\nHasil lengkap disimpan di hasilBackpropagation.txt")
print("Plot SSE disimpan sebagai error_backpropagation.png")
