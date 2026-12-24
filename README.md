# Tomato Leaf Disease Classification (Code Ocean Capsule)

Aplikasi web **Tomato Leaf Disease Classification** berbasis CNN yang dirancang untuk dijalankan secara mulus di **Code Ocean Capsule** maupun lingkungan Python lokal, menggunakan arsitektur **Dual-Mode Python (FastAPI Single-Port + Static HTML Exporter)** tanpa ketergantungan build Node.js.

> **Catatan Kejujuran Teknis:** Aplikasi ini memuat bobot asli `cnn_model.keras` secara *read-only* (`compile=False`), tidak melakukan training ulang, tidak menyertakan gambar demo/sampel, dan **tidak** menampilkan angka akurasi atau metrik evaluasi fiktif.

---

## Struktur Proyek

```text
tomato-leaf-classifier/
├── Models/
│   ├── cnn_model.keras          # Model Sequential asli (read-only, Keras 3.16.0)
│   └── class_indices.json       # Mapping 10 kelas asli
├── data/                        # Kosong (user-supplied images untuk Reproducible Run)
├── results/                     # Output laporan HTML & JSON
├── environment/
│   └── requirements.txt         # Dependensi Python (keras>=3.16.0, FastAPI, dll.)
├── code/
│   ├── run                      # Entrypoint Code Ocean Reproducible Run (non-interaktif)
│   ├── reproducible_run.py      # Verifikasi model + batch inference -> classification_report.html
│   ├── app.py                   # Server FastAPI single-port (UI + REST API)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Resolusi path otomatis (Code Ocean & lokal)
│   │   ├── preprocessing.py     # EXIF, RGB, resize 128×128, float32 / 255.0, batch
│   │   ├── predictor.py         # Read-only loader + compatibility loader Keras 3.x
│   │   ├── disease_catalog.py   # Deskripsi botani, patogen, dan gejala 10 kelas
│   │   └── html_exporter.py     # Generator laporan HTML mandiri (single & batch)
│   └── pages/
│       ├── index.html
│       └── static/
│           ├── styles.css
│           └── app.js
└── README.md
```

---

## Spesifikasi Model & Preprocessing

Detail faktual yang dibaca langsung dari arsip `Models/cnn_model.keras`:

- **Nama Model:** `cnn_tomat` (`Sequential`, 17 layer pada konfigurasi)
- **Input Tensor:** `(None, 128, 128, 3)` bertipe `float32`
- **Arsitektur:**
  - 6 blok `Conv2D` (`3×3`, `same`, `relu`) + `MaxPooling2D` (`2×2`) dengan filter: `8 → 16 → 32 → 64 → 128 → 256`
  - `Flatten` (`retrieval_features`, ukuran `1024`)
  - `Dropout` (`0.3`)
  - `Dense` (`256`, `relu`)
  - `Dense` (`10`, `softmax`)
- **Total Parameter:** `658,522` (*read-only*, `compile=False`)
- **Versi Keras Penyimpanan:** `3.16.0` (berisi `input_axes`/`output_axes` pada `GlorotUniform` dan `quantization_config` pada `Dense`)
- **Pipeline Preprocessing:**
  1. Validasi format (`JPG`, `JPEG`, `PNG`, `WEBP`) dan batas ukuran (`15 MB`)
  2. Koreksi orientasi EXIF (`ImageOps.exif_transpose`)
  3. Konversi ruang warna ke `RGB`
  4. Resize ke `128 × 128` (`PIL.Image.Resampling.BILINEAR`)
  5. Konversi ke `float32` dan normalisasi piksel dibagi `255.0` (rentang `0.0–1.0`)
  6. Penambahan dimensi batch menjadi `(1, 128, 128, 3)`

### Compatibility Loader (Read-Only)
`environment/requirements.txt` mencantumkan `keras>=3.16.0`. Apabila lingkungan Code Ocean menjalankan versi Keras 3.x yang lebih lama sehingga menolak argumen `input_axes`, `output_axes`, atau `quantization_config: null`, `code/core/predictor.py` otomatis menggunakan *read-only compatibility loader*:
- Membaca arsip `.keras` asli dalam mode *read-only* tanpa pernah menulis ulang file tersebut.
- Menghapus key khusus Keras 3.16 hanya di memori / salinan sementara (`tempfile.TemporaryDirectory`) sambil menjaga `model.weights.h5` tetap **identik bit-per-bit**.

### Format `class_indices.json` yang Didukung
Parser `load_class_mapping()` mempertahankan urutan indeks kelas persis sesuai isi file dan mendukung:
- `{"class_indices": {"Label": 0, ...}}` (format file yang dilampirkan)
- `{"Label": 0, ...}`
- `{"0": "Label", ...}`
- `["Label0", "Label1", ...]`

---

## Cara Memasang & Menjalankan di Code Ocean Capsule

### 1. Instalasi Dependensi
Tambahkan paket dari `environment/requirements.txt` ke lingkungan Capsule (menu **Environment → Python / pip**):

```bash
pip install -r environment/requirements.txt
```

### 2. Struktur Mount di Code Ocean
`code/core/config.py` menyelesaikan path secara otomatis dengan urutan prioritas:
1. Environment variable (`MODEL_DIR`, `DATA_DIR`, `RESULTS_DIR`, `MODEL_PATH`, `CLASS_INDICES_PATH`)
2. Mount standar Code Ocean (`/Models`, `/data`, `/results`)
3. Path lokal relatif terhadap root proyek (`./Models`, `./data`, `./results`)

Pastikan `cnn_model.keras` dan `class_indices.json` berada di `/Models/` (atau folder `Models/` proyek).

### 3. Mode A — Reproducible Run (`code/run`)
Klik **Reproducible Run** di Code Ocean (atau jalankan secara manual):

```bash
chmod +x code/run
./code/run
```

Yang dilakukan script:
- Memverifikasi `cnn_model.keras` dan `class_indices.json` secara *read-only*.
- Jika ada gambar pengguna (`JPG`/`JPEG`/`PNG`/`WEBP`) di folder `data/`, menjalankan inferensi batch nyata pada setiap gambar.
- Jika `data/` kosong, menyelesaikan verifikasi model dengan bersih tanpa *timeout* dan tanpa gambar sampel.
- Menghasilkan laporan HTML mandiri di `results/classification_report.html` dan ringkasan mesin di `results/summary.json`.

### 4. Mode B — Aplikasi Web Interaktif (Cloud Workstation / Lokal)
Jalankan server FastAPI single-port di Cloud Workstation atau komputer lokal:

```bash
cd code
uvicorn app:app --host 0.0.0.0 --port 8000
```

Atau langsung via Python:

```bash
python3 code/app.py
```

Akses melalui port `8000` (di Code Ocean Cloud Workstation, aktifkan port forwarding/preview pada port `8000` melalui konfigurasi **App Panel**).

#### Endpoint API
| Method | Endpoint | Fungsi |
| :--- | :--- | :--- |
| `GET` | `/` | Antarmuka web HTML/CSS/JS |
| `GET` | `/api/health` | Status model, mode loader, versi Keras, dan resolusi path |
| `GET` | `/api/model-info` | Metadata arsitektur lengkap & tabel layer model |
| `GET` | `/api/diseases` | Daftar 10 kelas dinamis sesuai urutan `class_indices.json` |
| `POST` | `/api/predict` | Upload gambar (`multipart/form-data`, field `file`) dan kembalikan prediksi + distribusi 10 kelas |
| `GET` | `/api/report/latest` | Unduh laporan HTML mandiri dari hasil klasifikasi terakhir |

---

## Verifikasi Lokal Cepat

```bash
# Cek sintaks semua modul Python
python3 -m py_compile code/app.py code/reproducible_run.py code/core/*.py

# Jalankan mode Reproducible Run
./code/run

# Jalankan server web interaktif
python3 code/app.py
```
