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

jika tidak mau menggunakan venv maka
cd TugasBesarNaivebayessML
py -m pip install -r requirements.txt
py -m uvicorn main:app --host 127.0.0.1 --port 8000

jika berhasil, akan muncul pesan seperti:
Uvicorn running on http://127.0.0.1:8000
```

Buka `http://127.0.0.1:8000`.

Jangan tutup terminal selama aplikasi digunakan dengan mengunakan CTRL+C

## Pengujian

Masukkan isi email pada halaman utama. Aplikasi menampilkan label SPAM atau BUKAN SPAM (HAM), serta probabilitas masing-masing kelas .

## Evaluasi model

Hasil pada data uji (random_state=42, test_size=0.2):

- Accuracy: 0.985
- Precision: 0.9601
- Recall: 0.9897
- F1-score: 0.9747

Model menggunakan PyTorch `EmbeddingBag` dan lapisan Linear, dengan file checkpoint `.pth`.

## jika bapak mau menggunakan colab saya sudah disediakan dengan ama file archive (1)

## contoh model spam

1. CONGRATULATIONS! You have won $1,000,000 in our lottery! You are our lucky winner. Claim your prize now by clicking the link below. Send your bank details immediately to receive your money!

2. Need money urgently? Get an instant loan up to $10,000 with no credit check. Guaranteed approval! Apply now and receive your money within minutes!

3. URGENT! Your bank account has been suspended. Please verify your account information immediately by clicking this link. Failure to verify will result in permanent account closure.

## contoh bukan spam

1. Hi John, I hope you're doing well. I wanted to check in and see if you're available for a meeting next week to discuss the project updates. Let me know your availability.

2. Dear valued customer, we appreciate your continued support. We would like to inform you about our upcoming product launch and invite you to attend the exclusive event. Please RSVP by clicking the link below.
