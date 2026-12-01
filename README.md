# Klasifikasi Motif Kain Berbasis Tekstur GLCM

Aplikasi desktop interaktif (GUI) dan *pipeline* klasifikasi motif pakaian (**Kotak**, **Garis**, dan **Polos**) menggunakan ekstraksi fitur tekstur *Gray-Level Co-occurrence Matrix* (GLCM) dan algoritma *Random Forest* (akurasi uji **95.83%**).

---

## Cara Menjalankan GUI Setelah Download ZIP

1. **Download ZIP** repositori ini (*Code $\rightarrow$ Download ZIP*), lalu **ekstrak** ke folder pilihan Anda.
2. Pastikan **Python 3.10+** sudah terpasang di komputer Windows Anda.
3. Klik dua kali file **`Jalankan_GUI.bat`**.
   * *Script akan otomatis memeriksa dependensi di `requirements.txt`, menginstalnya jika belum ada, lalu langsung membuka jendela GUI.*
   * Atau jalankan manual via terminal:
     ```bash
     pip install -r requirements.txt
     python src/app_gui.py
     ```

---

## Fitur Utama Aplikasi GUI

* **Upload 1 atau Banyak Gambar:** Klik **`+ Pilih Gambar (1 atau Banyak)`** untuk mengidentifikasi foto baju secara langsung.
* **3 Contoh Uji Siap Pakai:** Klik **`Muat 3 Contoh Uji`** untuk mencoba demo langsung menggunakan sampel motif Kotak, Garis, dan Polos di folder `samples/`.
* **Perbandingan 5 Algoritma Model:** Pilih *Random Forest* (95.83%), *SVM (Linear)* (87.50%), *KNN (k=3)* (83.33%), *SVM (RBF)* (75.00%), atau *KNN (k=5)* (66.67%) lewat dropdown di kanan atas.
* **Visualisasi & Analisis GLCM:** Menampilkan pratinjau citra asli vs *grayscale* $256 \times 256$, grafik probabilitas kelas, nilai fitur tekstur utama (*Contrast*, *Homogeneity*, *Dissimilarity*, *Energy*, *Correlation*), serta kesimpulan teksturnya.
* **Export CSV:** Simpan hasil prediksi batch ke file `.csv`.

---

## Struktur Repositori

```text
├── Jalankan_GUI.bat                 # Launcher instan GUI untuk Windows
├── Klasifikasi_Motif_Kain_GLCM.ipynb # Notebook untuk Google Colab / Jupyter
├── requirements.txt                 # Daftar pustaka Python
├── models/
│   └── glcm_models.joblib           # Model terlatih & StandardScaler siap pakai
├── samples/                         # 3 gambar contoh uji (Kotak, Garis, Polos)
├── results/                         # Grafik evaluasi & metrik eksperimen
└── src/
    ├── app_gui.py                   # Aplikasi GUI interaktif (Tkinter)
    └── pipeline.py                  # Pipeline ekstraksi fitur GLCM & pelatihan model
```
