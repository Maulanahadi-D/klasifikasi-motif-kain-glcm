import os
import sys
import glob
import queue
import shutil
import threading
import subprocess
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageTk, ImageOps
from skimage.feature import graycomatrix, graycoprops

# Resolve project root directory regardless of current working directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "Data Baju")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
MODEL_PATH = os.path.join(BASE_DIR, "models", "glcm_models.joblib")
PIPELINE_PATH = os.path.join(BASE_DIR, "src", "pipeline.py")

ANGLE_NAMES = ["0", "45", "90", "135"]

CLASS_COLORS = {
    "Kotak": {"bg": "#DBEAFE", "fg": "#1E40AF", "bar": "#2563EB", "badge": "#1D4ED8"},
    "Garis": {"bg": "#D1FAE5", "fg": "#065F46", "bar": "#059669", "badge": "#047857"},
    "Polos": {"bg": "#FEF3C7", "fg": "#92400E", "bar": "#D97706", "badge": "#B45309"},
}


def extract_single_image(image_path, img_size=(256, 256), distances=(1, 2),
                         angles=(0, np.pi/4, np.pi/2, 3*np.pi/4),
                         properties=('contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM')):
    """Load an image, preprocess to grayscale 256x256, and extract GLCM features."""
    with Image.open(image_path) as img:
        orig_size = img.size
        img_display = ImageOps.exif_transpose(img).convert("RGB")
        img_gray_pil = img.convert("L").resize(img_size, Image.Resampling.LANCZOS)
        img_gray_np = np.array(img_gray_pil, dtype=np.uint8)

    glcm = graycomatrix(
        img_gray_np,
        distances=list(distances),
        angles=list(angles),
        levels=256,
        symmetric=True,
        normed=True,
    )

    features = {}
    for prop in properties:
        val_matrix = graycoprops(glcm, prop)
        for d_idx, d in enumerate(distances):
            vals_at_d = val_matrix[d_idx, :]
            for a_idx, a_name in enumerate(ANGLE_NAMES):
                features[f"{prop}_d{d}_{a_name}"] = float(vals_at_d[a_idx])
            features[f"{prop}_d{d}_mean"] = float(np.mean(vals_at_d))
            features[f"{prop}_d{d}_std"] = float(np.std(vals_at_d))
            features[f"{prop}_d{d}_range"] = float(np.max(vals_at_d) - np.min(vals_at_d))

    return {
        "orig_size": orig_size,
        "img_display": img_display,
        "img_gray_pil": img_gray_pil,
        "features": features,
    }


def predict_from_bundle(bundle, features_dict, model_name):
    """Scale features and predict class + probabilities using selected model."""
    feature_cols = bundle["feature_cols"]
    scaler = bundle["scaler"]
    model = bundle["models"][model_name]

    x_vec = np.array([[features_dict[col] for col in feature_cols]], dtype=np.float64)
    x_scaled = scaler.transform(x_vec)

    pred_label = model.predict(x_scaled)[0]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x_scaled)[0]
        model_classes = list(model.classes_)
        prob_map = {cls: float(probs[model_classes.index(cls)]) for cls in bundle["classes"]}
    else:
        prob_map = {cls: (1.0 if cls == pred_label else 0.0) for cls in bundle["classes"]}

    confidence = prob_map.get(pred_label, 1.0)
    return pred_label, confidence, prob_map


def interpret_glcm_features(features, pred_label):
    """Generate a concise human-readable interpretation of the GLCM texture values."""
    c_mean = features.get("contrast_d1_mean", 0.0)
    h_mean = features.get("homogeneity_d1_mean", 0.0)
    corr_mean = features.get("correlation_d1_mean", 0.0)
    c_0 = features.get("contrast_d1_0", 0.0)
    c_90 = features.get("contrast_d1_90", 0.0)
    ratio = max(c_0, c_90) / (min(c_0, c_90) + 1e-6)

    if pred_label == "Polos":
        return (
            f"Homogenitas tinggi ({h_mean:.3f}) dan kontras rata-rata relatif rendah ({c_mean:.1f}) "
            "menunjukkan permukaan kain seragam tanpa transisi garis yang tajam."
        )
    elif pred_label == "Garis":
        if ratio >= 1.5:
            return (
                f"Terdeteksi perbedaan kontras arah yang jelas (0°={c_0:.1f} vs 90°={c_90:.1f}; "
                f"rasio={ratio:.2f}x), menandakan pola garis dominan searah."
            )
        return (
            f"Profil tekstur menunjukkan homogenitas menengah ({h_mean:.3f}), korelasi tinggi ({corr_mean:.3f}), "
            f"dan kontras arah 0°={c_0:.1f} vs 90°={c_90:.1f} yang konsisten dengan pola garis."
        )
    else:
        return (
            f"Homogenitas relatif rendah ({h_mean:.3f}) dengan kontras tinggi ({c_mean:.1f}; "
            f"0°={c_0:.1f}, 90°={c_90:.1f}), mencirikan perpotongan pola kisi kotak."
        )


class GLCMApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Klasifikasi Motif Kain GLCM — Sistem Identifikasi Interaktif")
        self.geometry("1180x760")
        self.minsize(980, 660)
        self.configure(bg="#F1F5F9")

        self.bundle = None
        self.items = []  # List of analyzed image dicts
        self.selected_index = None
        self.photo_refs = {}  # Keep PhotoImage references alive
        self._task_queue = queue.Queue()

        self._setup_styles()
        self._build_ui()
        self._load_model_bundle()
        self.after(50, self._poll_queue)

    def _poll_queue(self):
        try:
            while True:
                callback = self._task_queue.get_nowait()
                callback()
        except queue.Empty:
            pass
        self.after(50, self._poll_queue)

    def _setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=28, background="#FFFFFF", fieldbackground="#FFFFFF")
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"), background="#E2E8F0", foreground="#1E293B")
        style.map("Treeview", background=[("selected", "#2563EB")], foreground=[("selected", "#FFFFFF")])
        style.configure("TCombobox", font=("Segoe UI", 10))

    def _build_ui(self):
        # === HEADER ===
        header = tk.Frame(self, bg="#0F172A", height=68)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        title_frame = tk.Frame(header, bg="#0F172A")
        title_frame.pack(side="left", padx=20, pady=10)
        tk.Label(
            title_frame,
            text="Klasifikasi Motif Kain Berbasis Tekstur GLCM",
            font=("Segoe UI", 15, "bold"),
            fg="#FFFFFF",
            bg="#0F172A",
        ).pack(anchor="w")
        tk.Label(
            title_frame,
            text="Tambahkan 1 atau beberapa foto baju (Kotak, Garis, Polos) untuk identifikasi otomatis",
            font=("Segoe UI", 9),
            fg="#94A3B8",
            bg="#0F172A",
        ).pack(anchor="w")

        model_frame = tk.Frame(header, bg="#0F172A")
        model_frame.pack(side="right", padx=20)
        tk.Label(
            model_frame,
            text="Algoritma Model:",
            font=("Segoe UI", 9, "bold"),
            fg="#CBD5E1",
            bg="#0F172A",
        ).pack(side="left", padx=(0, 8))
        self.model_var = tk.StringVar(value="Random Forest")
        self.model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_var,
            state="readonly",
            width=18,
            values=["Random Forest", "SVM (Linear)", "SVM (RBF)", "KNN (k=3)", "KNN (k=5)"],
        )
        self.model_combo.pack(side="left")
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_changed)

        self.acc_badge = tk.Label(
            model_frame,
            text="Akurasi Uji: --",
            font=("Segoe UI", 9, "bold"),
            bg="#1E293B",
            fg="#38BDF8",
            padx=10,
            pady=4,
        )
        self.acc_badge.pack(side="left", padx=(10, 0))

        # === MAIN CONTAINER ===
        main = tk.Frame(self, bg="#F1F5F9")
        main.pack(fill="both", expand=True, padx=16, pady=16)

        # === LEFT PANEL (CONTROLS + FILE LIST) ===
        left_panel = tk.Frame(main, bg="#FFFFFF", width=370, highlightbackground="#CBD5E1", highlightthickness=1)
        left_panel.pack(side="left", fill="y", padx=(0, 14))
        left_panel.pack_propagate(False)

        ctrl_box = tk.Frame(left_panel, bg="#FFFFFF")
        ctrl_box.pack(fill="x", padx=14, pady=14)

        self.btn_add = tk.Button(
            ctrl_box,
            text="+ Pilih Gambar (1 atau Banyak)",
            font=("Segoe UI", 10, "bold"),
            bg="#2563EB",
            fg="#FFFFFF",
            activebackground="#1D4ED8",
            activeforeground="#FFFFFF",
            relief="flat",
            cursor="hand2",
            pady=9,
            command=self.add_images_dialog,
        )
        self.btn_add.pack(fill="x")

        sub_btns = tk.Frame(ctrl_box, bg="#FFFFFF")
        sub_btns.pack(fill="x", pady=(8, 0))

        tk.Button(
            sub_btns,
            text="Muat 3 Contoh Uji",
            font=("Segoe UI", 9),
            bg="#E2E8F0",
            fg="#1E293B",
            relief="flat",
            cursor="hand2",
            pady=5,
            command=self.load_demo_samples,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        tk.Button(
            sub_btns,
            text="Bersihkan Daftar",
            font=("Segoe UI", 9),
            bg="#FEE2E2",
            fg="#991B1B",
            relief="flat",
            cursor="hand2",
            pady=5,
            command=self.clear_list,
        ).pack(side="left", fill="x", expand=True, padx=(4, 0))

        # Summary count bar
        self.summary_var = tk.StringVar(value="Belum ada gambar yang dimuat")
        tk.Label(
            left_panel,
            textvariable=self.summary_var,
            font=("Segoe UI", 9, "bold"),
            bg="#F8FAFC",
            fg="#475569",
            anchor="w",
            padx=14,
            pady=6,
        ).pack(fill="x")

        # Treeview list
        tree_frame = tk.Frame(left_panel, bg="#FFFFFF")
        tree_frame.pack(fill="both", expand=True, padx=14, pady=8)

        self.tree = ttk.Treeview(
            tree_frame,
            columns=("file", "pred", "conf"),
            show="headings",
            selectmode="browse",
        )
        self.tree.heading("file", text="Nama File")
        self.tree.heading("pred", text="Motif")
        self.tree.heading("conf", text="Yakin")
        self.tree.column("file", width=165, anchor="w")
        self.tree.column("pred", width=75, anchor="center")
        self.tree.column("conf", width=65, anchor="center")

        scrollbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        # Bottom utility buttons
        bottom_box = tk.Frame(left_panel, bg="#FFFFFF")
        bottom_box.pack(fill="x", padx=14, pady=(4, 14))

        tk.Button(
            bottom_box,
            text="Export Hasil (.csv)",
            font=("Segoe UI", 9),
            bg="#F1F5F9",
            fg="#1E293B",
            relief="groove",
            cursor="hand2",
            pady=5,
            command=self.export_csv,
        ).pack(fill="x", pady=(0, 6))

        ds_row = tk.Frame(bottom_box, bg="#FFFFFF")
        ds_row.pack(fill="x")
        tk.Button(
            ds_row,
            text="Simpan ke Dataset",
            font=("Segoe UI", 9),
            bg="#ECFEFF",
            fg="#155E75",
            relief="groove",
            cursor="hand2",
            pady=5,
            command=self.save_to_dataset_dialog,
        ).pack(side="left", fill="x", expand=True, padx=(0, 4))

        self.btn_retrain = tk.Button(
            ds_row,
            text="Latih Ulang Model",
            font=("Segoe UI", 9),
            bg="#EEF2FF",
            fg="#3730A3",
            relief="groove",
            cursor="hand2",
            pady=5,
            command=self.retrain_pipeline,
        )
        self.btn_retrain.pack(side="left", fill="x", expand=True, padx=(4, 0))

        # === RIGHT PANEL (DETAIL & VISUALIZATION) ===
        self.right_panel = tk.Frame(main, bg="#F1F5F9")
        self.right_panel.pack(side="left", fill="both", expand=True)

        # Empty State
        self.empty_frame = tk.Frame(self.right_panel, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1)
        self.empty_frame.pack(fill="both", expand=True)
        tk.Label(
            self.empty_frame,
            text="Siap Mengidentifikasi Motif Kain",
            font=("Segoe UI", 16, "bold"),
            fg="#1E293B",
            bg="#FFFFFF",
        ).pack(pady=(160, 8))
        tk.Label(
            self.empty_frame,
            text="Klik tombol '+ Pilih Gambar (1 atau Banyak)' di sebelah kiri\n"
                 "untuk menambahkan foto baju (Kotak, Garis, atau Polos).\n\n"
                 "Atau klik 'Muat 3 Contoh Uji' untuk langsung mencoba demo.",
            font=("Segoe UI", 11),
            fg="#64748B",
            bg="#FFFFFF",
            justify="center",
        ).pack()

        # Active Detail Frame (hidden until an item is selected)
        self.detail_frame = tk.Frame(self.right_panel, bg="#F1F5F9")

        # 1. Prediction Banner Card
        self.banner_card = tk.Frame(self.detail_frame, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1)
        self.banner_card.pack(fill="x", pady=(0, 12))

        banner_top = tk.Frame(self.banner_card, bg="#FFFFFF")
        banner_top.pack(fill="x", padx=18, pady=(14, 8))

        self.pred_pill = tk.Label(
            banner_top,
            text="MOTIF: --",
            font=("Segoe UI", 18, "bold"),
            padx=16,
            pady=6,
        )
        self.pred_pill.pack(side="left")

        info_right = tk.Frame(banner_top, bg="#FFFFFF")
        info_right.pack(side="right")
        self.conf_label = tk.Label(
            info_right,
            text="Keyakinan: --%",
            font=("Segoe UI", 13, "bold"),
            fg="#0F172A",
            bg="#FFFFFF",
        )
        self.conf_label.pack(anchor="e")
        self.file_info_label = tk.Label(
            info_right,
            text="File: --",
            font=("Segoe UI", 9),
            fg="#64748B",
            bg="#FFFFFF",
        )
        self.file_info_label.pack(anchor="e")

        # Probability Bars
        prob_box = tk.Frame(self.banner_card, bg="#FFFFFF")
        prob_box.pack(fill="x", padx=18, pady=(4, 14))
        self.prob_bars = {}
        for cls in ["Kotak", "Garis", "Polos"]:
            row = tk.Frame(prob_box, bg="#FFFFFF")
            row.pack(fill="x", pady=3)
            tk.Label(row, text=cls, font=("Segoe UI", 9, "bold"), width=7, anchor="w", bg="#FFFFFF", fg="#334155").pack(side="left")
            bar_bg = tk.Canvas(row, height=14, bg="#E2E8F0", highlightthickness=0)
            bar_bg.pack(side="left", fill="x", expand=True, padx=8)
            pct_lbl = tk.Label(row, text="0.0%", font=("Segoe UI", 9, "bold"), width=7, anchor="e", bg="#FFFFFF", fg="#334155")
            pct_lbl.pack(side="right")
            self.prob_bars[cls] = (bar_bg, pct_lbl)

        # 2. Image Preview Row (Original vs Grayscale 256x256)
        preview_row = tk.Frame(self.detail_frame, bg="#F1F5F9")
        preview_row.pack(fill="both", expand=True, pady=(0, 12))

        orig_card = tk.Frame(preview_row, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1)
        orig_card.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.orig_title = tk.Label(orig_card, text="Foto Asli", font=("Segoe UI", 10, "bold"), bg="#F8FAFC", fg="#1E293B", pady=6)
        self.orig_title.pack(fill="x")
        self.orig_img_lbl = tk.Label(orig_card, bg="#FFFFFF")
        self.orig_img_lbl.pack(fill="both", expand=True, padx=10, pady=10)

        gray_card = tk.Frame(preview_row, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1)
        gray_card.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.gray_title = tk.Label(gray_card, text="Pra-pemrosesan GLCM (Grayscale 256×256)", font=("Segoe UI", 10, "bold"), bg="#F8FAFC", fg="#1E293B", pady=6)
        self.gray_title.pack(fill="x")
        self.gray_img_lbl = tk.Label(gray_card, bg="#FFFFFF")
        self.gray_img_lbl.pack(fill="both", expand=True, padx=10, pady=10)

        # 3. GLCM Feature Insight Card
        feat_card = tk.Frame(self.detail_frame, bg="#FFFFFF", highlightbackground="#CBD5E1", highlightthickness=1)
        feat_card.pack(fill="x")
        tk.Label(
            feat_card,
            text="Ekstraksi Fitur Tekstur GLCM pada Gambar Ini",
            font=("Segoe UI", 10, "bold"),
            bg="#F8FAFC",
            fg="#1E293B",
            anchor="w",
            padx=14,
            pady=6,
        ).pack(fill="x")

        self.feat_grid = tk.Frame(feat_card, bg="#FFFFFF")
        self.feat_grid.pack(fill="x", padx=14, pady=(8, 4))
        self.feat_labels = {}
        metrics_layout = [
            ("Contrast (Mean d=1)", "contrast_d1_mean"),
            ("Contrast 0° vs 90°", "contrast_0_90"),
            ("Homogeneity (Mean d=1)", "homogeneity_d1_mean"),
            ("Dissimilarity (Mean d=1)", "dissimilarity_d1_mean"),
            ("Energy (Mean d=1)", "energy_d1_mean"),
            ("Correlation (Mean d=1)", "correlation_d1_mean"),
        ]
        for idx, (label_text, key) in enumerate(metrics_layout):
            r, c = divmod(idx, 3)
            cell = tk.Frame(self.feat_grid, bg="#F8FAFC", padx=10, pady=6, highlightbackground="#E2E8F0", highlightthickness=1)
            cell.grid(row=r, column=c, sticky="ew", padx=4, pady=4)
            self.feat_grid.columnconfigure(c, weight=1)
            tk.Label(cell, text=label_text, font=("Segoe UI", 8), fg="#64748B", bg="#F8FAFC").pack(anchor="w")
            val_lbl = tk.Label(cell, text="--", font=("Segoe UI", 10, "bold"), fg="#0F172A", bg="#F8FAFC")
            val_lbl.pack(anchor="w")
            self.feat_labels[key] = val_lbl

        self.insight_lbl = tk.Label(
            feat_card,
            text="",
            font=("Segoe UI", 9, "italic"),
            fg="#334155",
            bg="#FFFFFF",
            wraplength=720,
            justify="left",
            anchor="w",
            padx=14,
            pady=8,
        )
        self.insight_lbl.pack(fill="x")

        # Status bar
        self.status_var = tk.StringVar(value="Siap.")
        tk.Label(
            self,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            bg="#E2E8F0",
            fg="#334155",
            anchor="w",
            padx=14,
            pady=4,
        ).pack(fill="x", side="bottom")

    def _load_model_bundle(self):
        if not os.path.exists(MODEL_PATH):
            self.status_var.set("Model belum ditemukan. Melatih model pertama kali...")
            messagebox.showinfo(
                "Model Belum Tersedia",
                "File model terlatih (models/glcm_models.joblib) belum ada.\n"
                "Klik OK untuk melatih model dari dataset 'Data Baju' sekarang."
            )
            self.retrain_pipeline()
            return

        try:
            self.bundle = joblib.load(MODEL_PATH)
            best_name = self.bundle.get("best_model_name", "Random Forest")
            self.model_combo.configure(values=list(self.bundle["models"].keys()))
            self.model_var.set(best_name)
            self._update_accuracy_badge()
            self.status_var.set(f"Model berhasil dimuat ({best_name}). Siap menerima gambar.")
        except Exception as exc:
            messagebox.showerror("Gagal Memuat Model", f"Terjadi kesalahan saat memuat model:\n{exc}")

    def _update_accuracy_badge(self):
        if not self.bundle:
            return
        eval_df = self.bundle.get("eval_df")
        name = self.model_var.get()
        if eval_df is not None:
            row = eval_df[eval_df["Algoritma"] == name]
            if not row.empty:
                acc_str = row.iloc[0]["Test Akurasi (%)"]
                self.acc_badge.config(text=f"Akurasi Uji: {acc_str}")
                return
        self.acc_badge.config(text="Akurasi Uji: --")

    def _on_model_changed(self, _event=None):
        self._update_accuracy_badge()
        if not self.bundle or not self.items:
            return
        model_name = self.model_var.get()
        for item in self.items:
            pred, conf, prob_map = predict_from_bundle(self.bundle, item["features"], model_name)
            item["pred"] = pred
            item["conf"] = conf
            item["prob_map"] = prob_map
        self._refresh_treeview()
        if self.selected_index is not None:
            self._display_item(self.selected_index)
        self.status_var.set(f"Model diubah ke {model_name}. Prediksi diperbarui.")

    def add_images_dialog(self):
        if not self.bundle:
            messagebox.showwarning("Model Belum Siap", "Tunggu hingga model selesai dimuat/dilatih.")
            return
        paths = filedialog.askopenfilenames(
            title="Pilih 1 atau Lebih Foto Baju",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All Files", "*.*")],
        )
        if not paths:
            return
        self._process_paths(list(paths))

    def load_demo_samples(self):
        if not self.bundle:
            messagebox.showwarning("Model Belum Siap", "Tunggu hingga model selesai dimuat/dilatih.")
            return
        demo_paths = []
        # Gunakan folder samples/ terlebih dahulu jika ada (ringkas untuk paket ZIP GitHub), atau fallback ke Data Baju/
        if os.path.isdir(SAMPLES_DIR):
            sample_files = sorted(glob.glob(os.path.join(SAMPLES_DIR, "*.jpg")))
            demo_paths.extend(sample_files)
        if not demo_paths:
            for cls in ["Kotak", "Garis", "Polos"]:
                files = sorted(glob.glob(os.path.join(DATA_DIR, cls, "*.jpg")))
                if files:
                    demo_paths.append(files[-1])
        if not demo_paths:
            messagebox.showwarning("Data Contoh Tidak Ditemukan", "Tidak ada foto di folder samples/ ataupun Data Baju/.")
            return
        self._process_paths(demo_paths)

    def _process_paths(self, paths):
        self.btn_add.config(state="disabled")
        self.status_var.set(f"Mengekstrak fitur GLCM untuk {len(paths)} gambar...")
        model_name = self.model_var.get()

        def worker():
            new_items = []
            errors = []
            for p in paths:
                try:
                    extracted = extract_single_image(
                        p,
                        img_size=tuple(self.bundle["img_size"]),
                        distances=tuple(self.bundle["distances"]),
                        angles=tuple(self.bundle["angles"]),
                        properties=tuple(self.bundle["properties"]),
                    )
                    pred, conf, prob_map = predict_from_bundle(self.bundle, extracted["features"], model_name)
                    new_items.append({
                        "filepath": p,
                        "filename": os.path.basename(p),
                        "orig_size": extracted["orig_size"],
                        "img_display": extracted["img_display"],
                        "img_gray_pil": extracted["img_gray_pil"],
                        "features": extracted["features"],
                        "pred": pred,
                        "conf": conf,
                        "prob_map": prob_map,
                    })
                except Exception as exc:
                    errors.append(f"{os.path.basename(p)}: {exc}")

            self._task_queue.put(lambda: self._on_process_done(new_items, errors))

        threading.Thread(target=worker, daemon=True).start()

    def _on_process_done(self, new_items, errors):
        self.btn_add.config(state="normal")
        if errors:
            messagebox.showerror("Sebagian Gambar Gagal Diproses", "\n".join(errors))
        if not new_items:
            self.status_var.set("Tidak ada gambar baru yang berhasil diproses.")
            return

        start_idx = len(self.items)
        self.items.extend(new_items)
        self._refresh_treeview()

        # Automatically select the first newly added image
        children = self.tree.get_children()
        if start_idx < len(children):
            self.tree.selection_set(children[start_idx])
            self.tree.see(children[start_idx])
            self._display_item(start_idx)

        self.status_var.set(f"Selesai mengidentifikasi {len(new_items)} gambar baru.")

    def _refresh_treeview(self):
        for row in self.tree.get_children():
            self.tree.delete(row)

        counts = {"Kotak": 0, "Garis": 0, "Polos": 0}
        for idx, item in enumerate(self.items):
            counts[item["pred"]] = counts.get(item["pred"], 0) + 1
            self.tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(item["filename"], item["pred"], f"{item['conf']*100:.1f}%"),
            )

        if not self.items:
            self.summary_var.set("Belum ada gambar yang dimuat")
        else:
            parts = [f"{k}: {v}" for k, v in counts.items() if v > 0]
            self.summary_var.set(f"Total: {len(self.items)} gambar | " + " • ".join(parts))

    def _on_tree_select(self, _event=None):
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self.selected_index = idx
        self._display_item(idx)

    def _display_item(self, idx):
        item = self.items[idx]
        self.selected_index = idx

        # Show detail view
        self.empty_frame.pack_forget()
        self.detail_frame.pack(fill="both", expand=True)

        pred = item["pred"]
        conf = item["conf"]
        colors = CLASS_COLORS.get(pred, {"bg": "#E2E8F0", "fg": "#1E293B", "bar": "#475569"})

        self.pred_pill.config(
            text=f"TERIDENTIFIKASI: {pred.upper()}",
            bg=colors["bg"],
            fg=colors["fg"],
        )
        self.conf_label.config(text=f"Keyakinan ({self.model_var.get()}): {conf*100:.1f}%")
        self.file_info_label.config(text=f"File: {item['filename']} ({item['orig_size'][0]}×{item['orig_size'][1]} px)")

        # Draw probability bars
        self.update_idletasks()
        for cls, (canvas, pct_lbl) in self.prob_bars.items():
            p = item["prob_map"].get(cls, 0.0)
            pct_lbl.config(text=f"{p*100:.1f}%")
            canvas.delete("all")
            w = max(canvas.winfo_width(), 200)
            fill_w = int(w * p)
            bar_color = CLASS_COLORS[cls]["bar"]
            if fill_w > 0:
                canvas.create_rectangle(0, 0, fill_w, 14, fill=bar_color, outline="")

        # Render preview images (fit within ~300x260)
        max_w, max_h = 310, 250
        orig_copy = item["img_display"].copy()
        orig_copy.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        orig_tk = ImageTk.PhotoImage(orig_copy)

        gray_copy = item["img_gray_pil"].copy()
        gray_copy.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
        gray_tk = ImageTk.PhotoImage(gray_copy)

        self.photo_refs["orig"] = orig_tk
        self.photo_refs["gray"] = gray_tk
        self.orig_img_lbl.config(image=orig_tk)
        self.gray_img_lbl.config(image=gray_tk)
        self.orig_title.config(text=f"Foto Asli ({item['orig_size'][0]}×{item['orig_size'][1]})")

        # Update GLCM metrics
        f = item["features"]
        self.feat_labels["contrast_d1_mean"].config(text=f"{f['contrast_d1_mean']:.2f}")
        self.feat_labels["contrast_0_90"].config(text=f"{f['contrast_d1_0']:.1f}  /  {f['contrast_d1_90']:.1f}")
        self.feat_labels["homogeneity_d1_mean"].config(text=f"{f['homogeneity_d1_mean']:.4f}")
        self.feat_labels["dissimilarity_d1_mean"].config(text=f"{f['dissimilarity_d1_mean']:.2f}")
        self.feat_labels["energy_d1_mean"].config(text=f"{f['energy_d1_mean']:.4f}")
        self.feat_labels["correlation_d1_mean"].config(text=f"{f['correlation_d1_mean']:.4f}")

        self.insight_lbl.config(text="Analisis Tekstur: " + interpret_glcm_features(f, pred))

    def clear_list(self):
        self.items.clear()
        self.selected_index = None
        self._refresh_treeview()
        self.detail_frame.pack_forget()
        self.empty_frame.pack(fill="both", expand=True)
        self.status_var.set("Daftar gambar dibersihkan.")

    def export_csv(self):
        if not self.items:
            messagebox.showinfo("Kosong", "Belum ada hasil identifikasi untuk diekspor.")
            return
        save_path = filedialog.asksaveasfilename(
            title="Simpan Hasil Identifikasi",
            defaultextension=".csv",
            initialfile="hasil_prediksi_motif_kain.csv",
            filetypes=[("CSV File", "*.csv")],
        )
        if not save_path:
            return

        rows = []
        for it in self.items:
            rows.append({
                "filename": it["filename"],
                "filepath": it["filepath"],
                "model": self.model_var.get(),
                "prediksi_motif": it["pred"],
                "keyakinan_%": round(it["conf"] * 100, 2),
                "prob_kotak_%": round(it["prob_map"].get("Kotak", 0) * 100, 2),
                "prob_garis_%": round(it["prob_map"].get("Garis", 0) * 100, 2),
                "prob_polos_%": round(it["prob_map"].get("Polos", 0) * 100, 2),
                "contrast_d1_mean": round(it["features"]["contrast_d1_mean"], 4),
                "homogeneity_d1_mean": round(it["features"]["homogeneity_d1_mean"], 4),
            })
        pd.DataFrame(rows).to_csv(save_path, index=False)
        messagebox.showinfo("Berhasil", f"Hasil identifikasi disimpan ke:\n{save_path}")

    def save_to_dataset_dialog(self):
        if self.selected_index is None:
            messagebox.showinfo("Pilih Gambar", "Pilih salah satu gambar dari daftar di sebelah kiri terlebih dahulu.")
            return
        item = self.items[self.selected_index]

        win = tk.Toplevel(self)
        win.title("Simpan Gambar ke Dataset")
        win.geometry("360x200")
        win.resizable(False, False)
        win.configure(bg="#FFFFFF")
        win.transient(self)
        win.grab_set()

        tk.Label(win, text=f"Simpan '{item['filename']}' ke folder kelas:", font=("Segoe UI", 10, "bold"), bg="#FFFFFF", fg="#1E293B").pack(pady=(16, 10))
        cls_var = tk.StringVar(value=item["pred"])
        for c in ["Kotak", "Garis", "Polos"]:
            tk.Radiobutton(win, text=c, variable=cls_var, value=c, font=("Segoe UI", 10), bg="#FFFFFF").pack(anchor="w", padx=40)

        def do_save():
            target_cls = cls_var.get()
            target_dir = os.path.join(DATA_DIR, target_cls)
            os.makedirs(target_dir, exist_ok=True)
            dest_path = os.path.join(target_dir, item["filename"])
            if os.path.exists(dest_path):
                base, ext = os.path.splitext(item["filename"])
                dest_path = os.path.join(target_dir, f"{base}_baru{ext}")
            shutil.copy2(item["filepath"], dest_path)
            win.destroy()
            messagebox.showinfo(
                "Tersimpan ke Dataset",
                f"Gambar disalin ke:\n{dest_path}\n\nKlik 'Latih Ulang Model' jika ingin menyertakan gambar ini ke training."
            )

        tk.Button(win, text="Simpan", font=("Segoe UI", 10, "bold"), bg="#2563EB", fg="#FFFFFF", relief="flat", padx=20, pady=6, command=do_save).pack(pady=12)

    def retrain_pipeline(self):
        self.btn_retrain.config(state="disabled")
        self.btn_add.config(state="disabled")
        self.status_var.set("Sedang melatih ulang seluruh model dari folder 'Data Baju' (sekitar 20-40 detik)...")

        def worker():
            try:
                res = subprocess.run(
                    [sys.executable, PIPELINE_PATH],
                    cwd=BASE_DIR,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self._task_queue.put(lambda out=res.stdout: self._on_retrain_done(True, out))
            except subprocess.CalledProcessError as exc:
                err_msg = exc.stderr or str(exc)
                self._task_queue.put(lambda msg=err_msg: self._on_retrain_done(False, msg))

        threading.Thread(target=worker, daemon=True).start()

    def _on_retrain_done(self, ok, msg):
        self.btn_retrain.config(state="normal")
        self.btn_add.config(state="normal")
        if ok:
            self._load_model_bundle()
            self._on_model_changed()
            messagebox.showinfo("Pelatihan Selesai", "Seluruh model dan grafik evaluasi berhasil diperbarui!")
        else:
            self.status_var.set("Gagal melatih ulang model.")
            messagebox.showerror("Error Pelatihan", f"Terjadi kesalahan:\n{msg[:800]}")


if __name__ == "__main__":
    app = GLCMApp()
    app.mainloop()
