# Klasifikasi Jenis Sampah (CNN) - UAS Praktikum AI, Kelompok 5

Iftitah Putri Syahna, Muhammad Farhan Alafif, Raisul Akram, Fira Ramadhani

Klasifikasi foto sampah ke enam kelas (cardboard, glass, metal, paper, plastic, trash) dengan transfer learning (EfficientNetB0), dibandingkan dengan baseline CNN dan MobileNetV2.

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `UAS_AI_Klasifikasi_Sampah.ipynb` | Pipeline lengkap: data, EDA, preprocessing, pelatihan, evaluasi, monitoring |
| `streamlit_app.py` | Aplikasi web Streamlit (inferensi, peringatan keyakinan rendah, log) |
| `requirements.txt` | Dependensi aplikasi |
| `model_sampah.keras`, `classes.json` | Artefak model (dihasilkan notebook) |
| `demo_cases/` | Satu kasus berhasil dan satu kasus gagal dari data uji |

## Menjalankan
- **Notebook:** buka di Google Colab dengan GPU, lalu run all. Dataset diunduh otomatis dari Kaggle (TrashNet, lisensi MIT).
- **Aplikasi lokal:** `pip install -r requirements.txt`, lalu `streamlit run streamlit_app.py`.
- **Deployment:** Streamlit Community Cloud dari repositori GitHub publik (Python 3.12, entrypoint `streamlit_app.py`).
