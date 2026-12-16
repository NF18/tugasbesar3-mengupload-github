# Aplikasi Klasifikasi Email Spam (PyTorch)

Aplikasi ini menggunakan model **PyTorch** yang disimpan dalam file `model_spam.pth`.
Model dilatih untuk membedakan email SPAM dan BUKAN SPAM (HAM).

## Struktur

- `main.py` — backend FastAPI dan pemanggilan model PyTorch
- `model_spam.pth` — model terlatih beserta kosakata (vocabulary)
- `index.html` — antarmuka aplikasi
- `requirements.txt` — dependensi

## Menjalankan di Windows

Buka terminal di folder proyek, lalu jalankan:

```powershell
py -m venv venv
venv\Scripts\activate
py -m pip install -r requirements.txt
py -m uvicorn main:app --reload
```

Buka `http://127.0.0.1:8000`.

Jangan tutup terminal selama aplikasi digunakan dengan mengunakan CTRL+C

## Pengujian
https://naive-bayes-ht7wcuyy0-doy-the-website.vercel.app/
Masukkan isi email pada halaman utama. Aplikasi menampilkan label SPAM atau BUKAN SPAM (HAM), serta probabilitas masing-masing kelas . 

## Evaluasi model

Hasil pada data uji (random_state=42, test_size=0.2):

- Accuracy: 0.985
- Precision: 0.9601
- Recall: 0.9897
- F1-score: 0.9747

Model menggunakan PyTorch `EmbeddingBag` dan lapisan Linear, dengan file checkpoint `.pth`.

## jika bapak mau menggunakan colab saya sudah disediakan dengan ama file archive (1)
