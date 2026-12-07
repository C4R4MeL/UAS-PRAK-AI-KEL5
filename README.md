# Klasifikasi Jenis Sampah dengan CNN

## Tentang proyek

Proyek UAS Praktikum AI Kelompok 5 ini membangun sistem klasifikasi gambar untuk mengenali jenis sampah berdasarkan foto. Sistem menerima satu gambar, memprosesnya dengan model CNN, kemudian menampilkan kelas dengan probabilitas tertinggi.

Model utama menggunakan transfer learning **EfficientNetB0**. Performa model juga dibandingkan dengan:

- CNN baseline sederhana;
- MobileNetV2 dengan transfer learning.

Tujuan pembandingannya adalah membuktikan bahwa transfer learning dapat memberikan F1-macro yang lebih baik daripada CNN baseline pada data uji.

## Identitas kelompok

| No | Nama |
|---|---|
| 1 | Iftitah Putri Syahna |
| 2 | Muhammad Farhan Alafif |
| 3 | Raisul Akram |
| 4 | Fira Ramadhani |

## Kelas sampah

Model mengklasifikasikan gambar ke enam kelas yang didefinisikan pada `classes.json`:

| Kelas | Contoh |
|---|---|
| `cardboard` | Kardus dan kemasan kertas tebal |
| `glass` | Botol atau wadah kaca |
| `metal` | Kaleng atau benda logam |
| `paper` | Kertas dan kemasan berbahan kertas |
| `plastic` | Botol, kantong, atau kemasan plastik |
| `trash` | Sampah umum atau limbah yang tidak termasuk lima kelas lain |

## Dataset dan metode

Dataset berasal dari **TrashNet** oleh Thung dan Yang, dengan 2.527 foto asli yang dibagikan melalui salinan Kaggle `asdasdasasdas/garbage-classification`. Setelah penghapusan duplikat, notebook menggunakan 2.524 gambar dalam enam kelas.

Metode utama yang digunakan:

1. Mengunduh dan memuat seluruh gambar beserta labelnya.
2. Memeriksa distribusi kelas, duplikat, ukuran gambar, dan kualitas data.
3. Membagi data secara stratified menjadi 70% data latih, 15% data validasi, dan 15% data uji.
4. Mengubah ukuran gambar menjadi 224 x 224 piksel.
5. Melakukan augmentasi pada data latih, seperti flip, rotasi, zoom, geser, perubahan kontras, dan kecerahan.
6. Menggunakan class weight untuk menangani ketidakseimbangan jumlah sampel.
7. Melatih baseline CNN, MobileNetV2, dan EfficientNetB0.
8. Memilih model terbaik berdasarkan F1-macro pada data validasi.
9. Mengevaluasi model terpilih satu kali pada data uji.

Karena jumlah data tidak seimbang, metrik utama yang digunakan adalah **F1-macro**, bukan accuracy saja. Seluruh analisis disertai dengan laporan per kelas, confusion matrix, dan analisis kesalahan.

## Arsitektur model

EfficientNetB0 digunakan sebagai backbone ImageNet. Pada tahap awal, bobot backbone dibekukan dan hanya kepala klasifikasi yang dilatih. Setelah itu, sebagian lapisan akhir dilakukan fine-tuning.

- Input: gambar RGB berukuran 224 x 224;
- Output: probabilitas untuk enam kelas;
- Fungsi aktivasi output: `softmax`;
- Ambang peringatan aplikasi: 60%.

Jika probabilitas prediksi tertinggi kurang dari 60%, aplikasi menampilkan peringatan bahwa hasil mungkin keliru dan pengguna perlu memeriksa gambar dengan lebih teliti.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `UAS_AI_Klasifikasi_Sampah.ipynb` | Pipeline pelatihan, EDA, preprocessing, perbandingan model, evaluasi, dan ringkasan hasil |
| `streamlit_app.py` | Antarmuka web untuk unggah gambar, prediksi, probabilitas kelas, peringatan keyakinan rendah, dan pencatatan log |
| `model_sampah.keras` | Artefak model terbaik yang siap dimuat |
| `classes.json` | Urutan nama kelas yang digunakan untuk menerjemahkan hasil prediksi |
| `requirements.txt` | Dependensi aplikasi |
| `monitoring_log.csv` | Dibuat otomatis saat aplikasi menerima prediksi; berisi waktu, prediksi, keyakinan, dan status keyakinan rendah |

## Menjalankan notebook

Notebook dirancang untuk dijalankan di Google Colab dengan GPU.

1. Unggah atau buka `UAS_AI_Klasifikasi_Sampah.ipynb` di Colab.
2. Pastikan runtime menggunakan GPU.
3. Jalankan seluruh cell dari atas ke bawah.
4. Notebook akan mengunduh dataset dari Kaggle dan menghasilkan artefak `model_sampah.keras` serta `classes.json`.

Pastikan kredensial Kaggle tersedia di lingkungan Colab jika proses unduhan meminta autentikasi.

## Menjalankan aplikasi secara lokal

Gunakan Python 3.12 disarankan karena sesuai konfigurasi deployment notebook.

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Buka URL lokal yang ditampilkan oleh Streamlit, lalu unggah foto sampah berformat JPG atau PNG. Model akan melakukan resize gambar menjadi 224 x 224 piksel sebelum melakukan inferensi.

## Pemantauan aplikasi

Setiap prediksi disimpan ke `monitoring_log.csv` dengan kolom:

- `time`;
- `pred`;
- `conf`;
- `low_conf`.

Kolom `low_conf` bernilai `1` ketika keyakinan prediksi kurang dari 60%. Catatan ini dapat digunakan untuk mengevaluasi gambar-gambar yang sering gagal atau memerlukan verifikasi manusia.

## Hasil dan keterbatasan

EfficientNetB0 terpilih berdasarkan F1-macro data validasi. Pada data uji, model transfer learning mencapai F1-macro sekitar 0,88, jelas melampaui baseline CNN yang sekitar 0,48.

Beberapa keterbatasan penting:

- dataset umumnya memiliki objek pada latar belakang putih, sehingga performa pada foto lapangan yang berantakan dapat menurun;
- kelas `trash` memiliki jumlah sampel paling sedikit;
- prediksi tidak selalu akurat meskipun keyakinannya tinggi;
- peringatan keyakinan rendah membantu, tetapi tidak menggantikan verifikasi manusia;
- aplikasi mendukung klasifikasi satu objek utama dalam satu gambar.

Pengembangan lanjutan dapat dilakukan dengan menambah foto berlatar nyata, menambah data kelas `trash`, melakukan validasi silang, dan mengkalibrasi probabilitas model.
