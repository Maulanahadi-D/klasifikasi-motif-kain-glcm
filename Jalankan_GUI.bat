@echo off
cd /d "%~dp0"
echo Memeriksa dependensi Python...
python -c "import skimage, sklearn, joblib, PIL, pandas, numpy" 2>nul
if %errorlevel% neq 0 (
    echo Menginstal dependensi dari requirements.txt...
    python -m pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo Gagal menginstal dependensi. Pastikan Python dan pip terpasang.
        pause
        exit /b 1
    )
)
echo Membuka aplikasi GUI Klasifikasi Motif Kain GLCM...
python src\app_gui.py
if %errorlevel% neq 0 pause
