import os
import glob
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

DATA_DIR = "Data Baju"
RESULTS_DIR = "results"
MODELS_DIR = "models"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

CLASSES = ["Kotak", "Garis", "Polos"]
IMG_SIZE = (256, 256)
DISTANCES = [1, 2]
ANGLES = [0, np.pi/4, np.pi/2, 3*np.pi/4]
ANGLE_NAMES = ["0", "45", "90", "135"]
PROPERTIES = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']

def preprocess_image(image_path, target_size=IMG_SIZE):
    """Load, convert to grayscale, and resize."""
    with Image.open(image_path) as img:
        img_gray = img.convert("L")
        img_resized = img_gray.resize(target_size, Image.Resampling.LANCZOS)
        return np.array(img_resized, dtype=np.uint8)

def extract_glcm_features(img_gray, distances=DISTANCES, angles=ANGLES):
    """Extract GLCM properties across distances and angles."""
    glcm = graycomatrix(img_gray, distances=distances, angles=angles, levels=256, symmetric=True, normed=True)
    
    features = {}
    for prop in PROPERTIES:
        val_matrix = graycoprops(glcm, prop) # shape: (len(distances), len(angles))
        for d_idx, d in enumerate(distances):
            vals_at_d = val_matrix[d_idx, :]
            for a_idx, a_name in enumerate(ANGLE_NAMES):
                features[f"{prop}_d{d}_{a_name}"] = vals_at_d[a_idx]
            features[f"{prop}_d{d}_mean"] = np.mean(vals_at_d)
            features[f"{prop}_d{d}_std"] = np.std(vals_at_d)
            features[f"{prop}_d{d}_range"] = np.max(vals_at_d) - np.min(vals_at_d)
    return features

def main():
    print("=== 1. MEMUAT DATASET & PRA-PEMROSESAN ===")
    dataset_records = []
    sample_images = {}

    for cls in CLASSES:
        cls_dir = os.path.join(DATA_DIR, cls)
        files = sorted(glob.glob(os.path.join(cls_dir, "*.jpg")))
        print(f"Kelas '{cls}': {len(files)} gambar ditemukan.")
        if files:
            sample_images[cls] = files[0]
        for f in files:
            dataset_records.append({
                "filepath": f,
                "filename": os.path.basename(f),
                "label": cls
            })

    df_meta = pd.DataFrame(dataset_records)
    print(f"Total gambar: {len(df_meta)}")
    print(df_meta['label'].value_counts())

    # Visualisasi Sampel Pra-pemrosesan
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    for row_idx, cls in enumerate(CLASSES):
        fpath = sample_images[cls]
        with Image.open(fpath) as orig:
            orig_rgb = orig.convert("RGB")
            orig_gray = orig.convert("L")
            resized_gray = orig_gray.resize(IMG_SIZE, Image.Resampling.LANCZOS)
            
            axes[row_idx, 0].imshow(orig_rgb)
            axes[row_idx, 0].set_title(f"Asli: {cls} ({orig.size[0]}x{orig.size[1]})")
            axes[row_idx, 0].axis('off')
            
            axes[row_idx, 1].imshow(orig_gray, cmap='gray')
            axes[row_idx, 1].set_title(f"Grayscale: {cls}")
            axes[row_idx, 1].axis('off')
            
            axes[row_idx, 2].imshow(resized_gray, cmap='gray')
            axes[row_idx, 2].set_title(f"Resized: {cls} (256x256)")
            axes[row_idx, 2].axis('off')
            
    plt.tight_layout()
    sample_plot_path = os.path.join(RESULTS_DIR, "sample_preprocessing.png")
    plt.savefig(sample_plot_path, dpi=200)
    plt.close()
    print(f"Gambar pra-pemrosesan disimpan di: {sample_plot_path}")

    # Ekstraksi Fitur
    print("\n=== 2. EKSTRAKSI FITUR GLCM ===")
    feature_list = []
    for idx, row in df_meta.iterrows():
        img_gray = preprocess_image(row['filepath'])
        feat = extract_glcm_features(img_gray)
        feat['filename'] = row['filename']
        feat['label'] = row['label']
        feature_list.append(feat)

    df_features = pd.DataFrame(feature_list)
    csv_path = os.path.join(RESULTS_DIR, "glcm_features.csv")
    df_features.to_csv(csv_path, index=False)
    print(f"Fitur GLCM berhasil diekstrak! Dimensi: {df_features.shape}")
    print(f"Disimpan ke: {csv_path}")

    # Visualisasi Distribusi Fitur Kunci
    key_features = ['contrast_d1_mean', 'dissimilarity_d1_mean', 'homogeneity_d1_mean', 'energy_d1_mean', 'correlation_d1_mean', 'contrast_d1_std']
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, kf in enumerate(key_features):
        sns.boxplot(x='label', y=kf, hue='label', data=df_features, ax=axes[i], palette='Set2', legend=False)
        axes[i].set_title(f"Distribusi: {kf}", fontsize=11, fontweight='bold')
        axes[i].set_xlabel("Kelas Motif")
        axes[i].set_ylabel("Nilai Fitur")
    plt.suptitle("Distribusi Fitur Tekstur GLCM per Kelas Motif Kain", fontsize=14, fontweight='bold')
    plt.tight_layout()
    feat_dist_path = os.path.join(RESULTS_DIR, "feature_distributions.png")
    plt.savefig(feat_dist_path, dpi=200)
    plt.close()
    print(f"Grafik distribusi fitur disimpan di: {feat_dist_path}")

    # Pemisahan Fitur dan Label
    feature_cols = [c for c in df_features.columns if c not in ['filename', 'label', 'filepath']]
    X = df_features[feature_cols].values
    y = df_features['label'].values
    filenames = df_features['filename'].values

    # Pembagian Train / Test (80:20 Stratified)
    X_train, X_test, y_train, y_test, fn_train, fn_test = train_test_split(
        X, y, filenames, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\nPembagian Data: Train={len(X_train)} (80%), Test={len(X_test)} (20%)")

    # Standardisasi Fitur (Scaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    X_all_scaled = scaler.transform(X)

    # Inisialisasi Model Klasifikasi
    models = {
        "SVM (Linear)": SVC(kernel='linear', C=1.0, probability=True, random_state=42),
        "SVM (RBF)": SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42),
        "KNN (k=3)": KNeighborsClassifier(n_neighbors=3, metric='euclidean'),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, metric='euclidean'),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    }

    print("\n=== 3. TRAINING & EVALUASI MODEL ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    eval_results = []
    test_predictions = {}

    for name, model in models.items():
        # 5-Fold Cross Validation pada seluruh dataset
        cv_scores = cross_val_score(model, X_all_scaled, y, cv=cv, scoring='accuracy')
        
        # Fit pada Train set
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        test_predictions[name] = y_pred

        acc = accuracy_score(y_test, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='macro', zero_division=0)
        
        eval_results.append({
            "Algoritma": name,
            "CV Akurasi (5-Fold Mean)": f"{cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%",
            "CV Mean": cv_scores.mean(),
            "Test Akurasi": acc,
            "Test Akurasi (%)": f"{acc*100:.2f}%",
            "Macro Precision": f"{prec*100:.2f}%",
            "Macro Recall": f"{rec*100:.2f}%",
            "Macro F1-Score": f"{f1*100:.2f}%",
            "Precision_val": prec,
            "Recall_val": rec,
            "F1_val": f1
        })

    df_eval = pd.DataFrame(eval_results)
    print("\nRingkasan Performa Algoritma pada Test Set (80:20):")
    display_cols = ["Algoritma", "Test Akurasi (%)", "Macro Precision", "Macro Recall", "Macro F1-Score", "CV Akurasi (5-Fold Mean)"]
    print(df_eval[display_cols].to_string(index=False))

    df_eval.to_csv(os.path.join(RESULTS_DIR, "evaluation_metrics.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "evaluation_metrics.md"), "w") as f:
        f.write(df_eval[display_cols].to_markdown(index=False))

    # Visualisasi Bar Chart Perbandingan Akurasi
    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(df_eval))
    width = 0.35
    ax.bar(x_pos - width/2, df_eval["Test Akurasi"] * 100, width, label='Test Accuracy (80:20)', color='#3498db')
    ax.bar(x_pos + width/2, df_eval["CV Mean"] * 100, width, label='5-Fold CV Mean', color='#2ecc71')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df_eval["Algoritma"], rotation=15, fontweight='bold')
    ax.set_ylabel("Akurasi (%)", fontweight='bold')
    ax.set_title("Perbandingan Performa Model Klasifikasi Motif Kain (GLCM)", fontsize=13, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.legend()
    for i in x_pos:
        ax.text(i - width/2, df_eval.loc[i, "Test Akurasi"] * 100 + 1.5, f"{df_eval.loc[i, 'Test Akurasi']*100:.1f}%", ha='center', fontsize=9)
        ax.text(i + width/2, df_eval.loc[i, "CV Mean"] * 100 + 1.5, f"{df_eval.loc[i, 'CV Mean']*100:.1f}%", ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=200)
    plt.close()

    # Visualisasi Confusion Matrix untuk semua model
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    for idx, (name, y_pred) in enumerate(test_predictions.items()):
        cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                    xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
        axes[idx].set_title(f"Confusion Matrix: {name}", fontweight='bold')
        axes[idx].set_xlabel("Prediksi")
        axes[idx].set_ylabel("Aktual")
    
    # Hide unused 6th subplot
    axes[5].axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=200)
    plt.close()
    print(f"Confusion matrix disimpan di: {os.path.join(RESULTS_DIR, 'confusion_matrices.png')}")

    # Analisis Kasus Berhasil vs Misklasifikasi
    best_model_name = df_eval.sort_values(by="Test Akurasi", ascending=False).iloc[0]["Algoritma"]
    best_pred = test_predictions[best_model_name]
    
    misclassified = []
    for fn, true_l, pred_l in zip(fn_test, y_test, best_pred):
        if true_l != pred_l:
            misclassified.append({"filename": fn, "true": true_l, "pred": pred_l})
            
    print(f"\nModel Terbaik: {best_model_name}")
    print(f"Jumlah sampel salah klasifikasi pada test set ({best_model_name}): {len(misclassified)}")
    for m in misclassified:
        print(f"  - File: {m['filename']} | Label Asli: {m['true']} | Terprediksi: {m['pred']}")

    # Detail Classification Report Model Terbaik
    report_best = classification_report(y_test, best_pred, labels=CLASSES, target_names=CLASSES, output_dict=True)
    df_rep = pd.DataFrame(report_best).transpose()
    df_rep.to_csv(os.path.join(RESULTS_DIR, "best_model_classification_report.csv"))
    print("\nClassification Report Model Terbaik:")
    print(classification_report(y_test, best_pred, labels=CLASSES, target_names=CLASSES))

    # Simpan Model & Scaler untuk Aplikasi GUI Interaktif
    model_bundle_path = os.path.join(MODELS_DIR, "glcm_models.joblib")
    joblib.dump({
        "scaler": scaler,
        "models": models,
        "best_model_name": best_model_name,
        "feature_cols": feature_cols,
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "distances": DISTANCES,
        "angles": ANGLES,
        "properties": PROPERTIES,
        "eval_df": df_eval
    }, model_bundle_path)
    print(f"Bundle model terlatih disimpan di: {model_bundle_path}")

    # Feature Importance untuk Random Forest
    rf_model = models["Random Forest"]
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15] # Top 15 features
    top_features = [feature_cols[i] for i in indices]
    top_importances = importances[indices]

    plt.figure(figsize=(10, 6))
    plt.barh(range(len(indices)), top_importances[::-1], color='#16a085', align='center')
    plt.yticks(range(len(indices)), [top_features[i] for i in range(len(indices))][::-1], fontsize=9)
    plt.xlabel('Tingkat Kepentingan Relatif (Feature Importance)', fontweight='bold')
    plt.title('Top 15 Fitur GLCM Paling Berpengaruh (Random Forest)', fontsize=12, fontweight='bold')
    plt.tight_layout()
    feat_imp_path = os.path.join(RESULTS_DIR, "feature_importance_rf.png")
    plt.savefig(feat_imp_path, dpi=200)
    plt.close()
    print(f"Grafik feature importance disimpan di: {feat_imp_path}")

    # Plot Visualisasi Sampel Misklasifikasi (jika ada)
    if misclassified:
        fig, axes = plt.subplots(1, len(misclassified), figsize=(4 * len(misclassified), 4))
        if len(misclassified) == 1:
            axes = [axes]
        for ax, m in zip(axes, misclassified):
            # cari path gambar
            f_path = df_meta[df_meta['filename'] == m['filename']]['filepath'].values[0]
            with Image.open(f_path) as im:
                ax.imshow(im)
            ax.set_title(f"File: {m['filename']}\nAsli: {m['true']} | Pred: {m['pred']}", color='red', fontweight='bold', fontsize=10)
            ax.axis('off')
        plt.suptitle("Kasus Misklasifikasi pada Test Set", fontsize=12, fontweight='bold')
        plt.tight_layout()
        misclass_path = os.path.join(RESULTS_DIR, "misclassified_samples.png")
        plt.savefig(misclass_path, dpi=200)
        plt.close()
        print(f"Visualisasi misklasifikasi disimpan di: {misclass_path}")

    print("\n=== EKSPERIMEN SELESAI DENGAN SUKSES! ===")

if __name__ == "__main__":
    main()
