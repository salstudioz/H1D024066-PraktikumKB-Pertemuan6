# Pertemuan 6
 
Topik: Jaringan Syaraf Tiruan — Perceptron dan Backpropagation

---

## Deskripsi

Repository ini berisi implementasi dua algoritma Jaringan Syaraf Tiruan (JST) menggunakan Python:

1. **Perceptron** — digunakan untuk menyelesaikan masalah OR dengan data bipolar
2. **Backpropagation** — digunakan untuk menyelesaikan masalah XOR dengan data bipolar

---

## Struktur File

```
.
├── Perceptron.py           # Implementasi kelas Perceptron
├── Perceptron_or.py        # Runner masalah OR menggunakan Perceptron
├── Backpropagation.py      # Implementasi kelas Backpropagation
└── Backpropagation_xor.py  # Runner masalah XOR menggunakan Backpropagation
```

---

## Spesifikasi Masalah

### Masalah OR (Perceptron)

| X1 | X2 | Target |
|----|----|--------|
|  1 |  1 |  1     |
|  1 | -1 |  1     |
| -1 |  1 |  1     |
| -1 | -1 | -1     |

- Tipe data: bipolar
- Learning rate: 0.1
- Bobot dan bias awal: 0
- Max epoch: 10
- Fungsi aktivasi: step function bipolar

### Masalah XOR (Backpropagation)

| X1 | X2 | Target |
|----|----|--------|
|  1 |  1 | -1     |
|  1 | -1 |  1     |
| -1 |  1 |  1     |
| -1 | -1 | -1     |

- Tipe data: bipolar
- Learning rate: 0.3
- Bobot dan bias awal: random
- Max epoch: 1000
- Target error (SSE): 0.001
- Fungsi aktivasi: sigmoid bipolar (tanh)
- Arsitektur: 2 input — 2 hidden — 1 output

---

## Cara Menjalankan

Pastikan Python dan library yang dibutuhkan sudah terinstal.

```bash
pip install numpy matplotlib
```

Jalankan Perceptron untuk masalah OR:

```bash
python Perceptron_or.py
```

Jalankan Backpropagation untuk masalah XOR:

```bash
python Backpropagation_xor.py
```

---

## Output

Setelah program dijalankan, akan dihasilkan:

- `HasilPerceptron.txt` — log perhitungan setiap iterasi dan epoch Perceptron, termasuk nilai bobot, bias, error, dan kondisi berhenti
- `hasilBackpropagation.txt` — log perhitungan forward dan backward propagation setiap data per epoch, termasuk nilai delta, bobot baru, dan SSE
- `decision_boundary_epoch_N.png` — visualisasi garis pemisah Perceptron pada setiap epoch
- `error_backpropagation.png` — grafik penurunan SSE Backpropagation setiap epoch

---

## Hasil Eksekusi

**Perceptron — OR:**  
Pelatihan berhenti pada epoch ke-3 karena SSE mencapai 0.  
Bobot akhir: `[0.2, 0.2]` | Bias akhir: `0.2`

**Backpropagation — XOR:**  
Pelatihan berhenti pada epoch ke-382 karena SSE (0.000998) sudah di bawah target error 0.001.

---

## Konsep Singkat

**Perceptron** adalah model JST berlayer tunggal yang belajar menggunakan aturan Delta Rule. Cocok untuk masalah yang dapat dipisahkan secara linier.

**Backpropagation** adalah model JST multilayer yang memiliki hidden layer di antara input dan output. Perubahan bobot dilakukan melalui dua tahap: forward propagation untuk menghitung output, dan backward propagation untuk memperbaiki bobot berdasarkan error.

---

## Dependensi

- Python 3.x
- NumPy
- Matplotlib
