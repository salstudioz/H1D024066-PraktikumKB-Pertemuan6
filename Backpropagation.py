# Import library
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# Buat kelas Backpropagation
class Backpropagation:
    # Simpan learning rate, epoch, dan target error dalam konstruktor
    # serta inisialisasi bobot dan bias awal random
    def __init__(self, alpha, epoch, target_error):
        self.alpha = alpha
        self.epoch = epoch
        self.target_error = target_error
        self.n_input  = 2
        self.n_hidden = 2
        self.n_output = 1

        # Bobot dan bias diinisialisasi secara random [0, 1)
        np.random.seed(42)   # seed agar hasil reproducible
        self.w_hidden = np.random.rand(self.n_input,  self.n_hidden)
        self.b_hidden = np.random.rand(1, self.n_hidden)
        self.w_output = np.random.rand(self.n_hidden, self.n_output)
        self.b_output = np.random.rand(1, self.n_output)

    # Fungsi aktivasi sigmoid bipolar (tanh)
    def bi_sigmoid(self, x):
        return np.tanh(x)

    # Turunan fungsi tanh (asumsi x = output tanh)
    def deriv_bi_sigmoid(self, x):
        return 1 - x ** 2

    # Fungsi plot penurunan SSE tiap epoch
    def plot_error(self, errors, epoch):
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, epoch + 1), errors, linestyle='-', color='b', label='SSE')
        final_error = errors[-1]
        plt.annotate(
            f'Epoch {epoch}, SSE: {final_error:.4f}',
            xy=(epoch, final_error),
            xytext=(max(1, epoch - len(errors) * 0.2), final_error + 0.05),
            arrowprops=dict(facecolor='black', arrowstyle="->"),
            fontsize=10, color='red'
        )
        plt.title('Perbaikan Error Setiap Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Sum Square Error (SSE)')
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig('error_backpropagation.png')
        plt.close()
        print("  [Plot disimpan: error_backpropagation.png]")

    # Fungsi utama Backpropagation
    def fit(self, X, t):
        errors_per_epoch = []

        with open("hasilBackpropagation.txt", "w") as f:
            f.write("Masalah XOR dengan Backpropagation\n")
            f.write("-----------------------------------\n")
            f.write(f"Input  :\n{X}\n")
            f.write(f"Target :\n{t}\n\n")
            f.write(f"Bobot awal hidden layer :\n{self.w_hidden}\n\n")
            f.write(f"Bias awal hidden layer  :\n{self.b_hidden}\n\n")
            f.write(f"Bobot awal output layer :\n{self.w_output}\n\n")
            f.write(f"Bias awal output layer  :\n{self.b_output}\n\n")
            f.write(f"Learning rate : {self.alpha}\n")
            f.write(f"Max Epoch     : {self.epoch}\n\n")

            for epoch in range(self.epoch):
                f.write("=" * 50 + "\n")
                f.write(f"Epoch {epoch + 1}/{self.epoch}\n")
                f.write("=" * 50 + "\n")

                total_error = 0
                count = 1
                output = np.array([])

                for xi, target in zip(X, t):
                    f.write(f"\nData ke-{count}\n")
                    f.write("-" * 40 + "\n")

                    # ---- FORWARD PROPAGATION ----
                    f.write("--- Forward Propagation ---\n")

                    h_in = np.dot(xi, self.w_hidden) + self.b_hidden
                    f.write(f"Operasi input ke hidden layer:\n{h_in}\n\n")

                    h = self.bi_sigmoid(h_in)
                    f.write(f"Aktivasi hidden layer (tanh):\n{h}\n\n")

                    y_in = np.dot(h, self.w_output) + self.b_output
                    f.write(f"Operasi hidden ke output layer:\n{y_in}\n\n")

                    y = self.bi_sigmoid(y_in)
                    output = np.append(output, y)
                    f.write(f"Aktivasi output layer (tanh):\n{y}\n\n")

                    # ---- BACKWARD PROPAGATION ----
                    f.write("--- Backward Propagation ---\n")

                    error = target - y
                    total_error += np.sum(error ** 2)
                    f.write(f"Error output:\n{error}\n\n")

                    d_y = error * self.deriv_bi_sigmoid(y)
                    f.write(f"Delta output (d_y):\n{d_y}\n\n")

                    error_h = np.dot(d_y, self.w_output.T)
                    f.write(f"Error hidden layer:\n{error_h}\n\n")

                    d_h = error_h * self.deriv_bi_sigmoid(h)
                    f.write(f"Delta hidden layer (d_h):\n{d_h}\n\n")

                    # Update bobot & bias output layer
                    self.w_output += np.dot(h.T, d_y) * self.alpha
                    f.write(f"Bobot output layer baru:\n{self.w_output}\n\n")

                    self.b_output += np.sum(d_y, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bias output layer baru:\n{self.b_output}\n\n")

                    # Update bobot & bias hidden layer
                    self.w_hidden += np.dot(xi.reshape(self.n_input, 1), d_h) * self.alpha
                    f.write(f"Bobot hidden layer baru:\n{self.w_hidden}\n\n")

                    self.b_hidden += np.sum(d_h, axis=0, keepdims=True) * self.alpha
                    f.write(f"Bias hidden layer baru:\n{self.b_hidden}\n")
                    f.write("-" * 50 + "\n")

                    count += 1

                # SSE rata-rata tiap epoch
                average_error = total_error / len(X)
                errors_per_epoch.append(average_error)

                f.write(f"\nOutput epoch ini : {output.reshape(1, 4)}\n")
                f.write(f"Sum Square Error (SSE) epoch ke-{epoch + 1}: {average_error}\n")

                # Kondisi berhenti
                if average_error < self.target_error or epoch + 1 == self.epoch:
                    f.write("\n" + "=" * 80 + "\n")
                    f.write(f"Pelatihan berhenti pada epoch ke-{epoch + 1} karena ")
                    f.write(
                        "SSE mencapai target.\n"
                        if average_error < self.target_error
                        else "max epoch tercapai.\n"
                    )
                    f.write(f"\nBobot akhir hidden layer :\n{self.w_hidden}\n\n")
                    f.write(f"Bias akhir hidden layer  :\n{self.b_hidden}\n\n")
                    f.write(f"Bobot akhir output layer :\n{self.w_output}\n\n")
                    f.write(f"Bias akhir output layer  :\n{self.b_output}\n")

                    print(f"\nBackpropagation berhenti pada epoch ke-{epoch + 1}")
                    print(f"SSE akhir : {average_error:.6f}")
                    self.plot_error(errors_per_epoch, epoch + 1)
                    break

                # Cetak progress setiap 100 epoch
                if (epoch + 1) % 100 == 0:
                    print(f"  Epoch {epoch + 1:4d}/{self.epoch} | SSE: {average_error:.6f}")
