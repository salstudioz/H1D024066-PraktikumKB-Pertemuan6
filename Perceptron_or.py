# Import library
import numpy as np
import Perceptron as p

# Inisialisasi input dan target (bipolar)
X = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
t = np.array([[1], [1], [1], [-1]])

print("=" * 50)
print("  Masalah OR dengan Perceptron")
print("=" * 50)
print(f"Input  :\n{X}")
print(f"Target :\n{t}")
print(f"Learning rate : 0.1")
print(f"Max Epoch     : 10")
print()

# Pemanggilan model Perceptron
model = p.Perceptron(alpha=0.1, epoch=10)
model.fit(X, t)

print("\nHasil lengkap disimpan di HasilPerceptron.txt")
print("Plot decision boundary disimpan sebagai PNG tiap epoch.")
