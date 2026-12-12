"""
Plant (Tomato) Disease Detection using Image Processing + Machine Learning
===========================================================================
Goal    : Look at a photo of a tomato leaf and say whether it is healthy or
          which disease it has.
Classes : Healthy | Early Blight | Late Blight | Leaf Mold
Dataset : PlantVillage (public, CC0). 120 images per class are included in data/.
Pipeline: image -> resize -> colour + texture features -> classifier -> prediction

Run     : python plant_disease_detection.py
"""

import os
import glob
import json
import numpy as np
import cv2                                            # OpenCV: image processing
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops   # texture features
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

np.random.seed(42)
os.makedirs("results", exist_ok=True)
IMG_SIZE = 128          # every image is resized to 128x128 pixels

# ---------------------------------------------------------------------
# STEP 1: LOAD IMAGES  (folder name = class label)
# ---------------------------------------------------------------------
class_dirs = sorted(d for d in os.listdir("data") if os.path.isdir(f"data/{d}"))
class_names = [d.replace("Tomato___", "").replace("_", " ") for d in class_dirs]
print("Classes:", class_names)

paths, labels = [], []
for idx, d in enumerate(class_dirs):
    for p in glob.glob(f"data/{d}/*"):
        paths.append(p); labels.append(idx)
labels = np.array(labels)
print("Total images:", len(paths))

# ---------------------------------------------------------------------
# STEP 2: IMAGE PRE-PROCESSING
# ---------------------------------------------------------------------
def preprocess(path):
    img = cv2.imread(path)                            # read image (OpenCV loads as BGR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))       # same size for every image
    img = cv2.GaussianBlur(img, (3, 3), 0)            # light blur removes noise
    return img

# ---------------------------------------------------------------------
# STEP 3: FEATURE EXTRACTION
# ---------------------------------------------------------------------
# A classic ML model can't take raw pixels well, so we describe each leaf with
# numbers that capture what a human expert looks at:
#   (a) COLOUR  - diseased spots are brown/yellow, healthy tissue is green
#   (b) TEXTURE - lesions make the surface rougher / patchier
#   (c) LESION AREA - how much of the leaf is NOT healthy green
def extract_features(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # (a) Colour histograms in HSV space (Hue, Saturation, Value), 16 bins each.
    #     HSV is better than RGB because 'Hue' describes the actual colour.
    colour = []
    for ch, rng in zip(range(3), [(0, 180), (0, 256), (0, 256)]):
        h = cv2.calcHist([hsv], [ch], None, [16], rng).ravel()
        colour.extend(h / h.sum())                    # normalise so image size doesn't matter

    # (b) Texture:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    #   - LBP (Local Binary Pattern): compares each pixel with its neighbours
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_hist, _ = np.histogram(lbp, bins=10, range=(0, 10), density=True)
    #   - GLCM (Gray-Level Co-occurrence Matrix): contrast, homogeneity, energy...
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    glcm_feats = [graycoprops(glcm, p)[0, 0] for p in
                  ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"]]

    # (c) Lesion segmentation: pixels in the "green" hue range = healthy tissue.
    #     Everything else on the leaf that is bright enough = unhealthy / spotted.
    green = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    leaf = cv2.inRange(hsv, (0, 30, 30), (180, 255, 255))   # rough leaf mask (no white/black bg)
    leaf_px = max(int(leaf.sum() / 255), 1)
    green_ratio = (green.sum() / 255) / leaf_px
    brown = cv2.inRange(hsv, (5, 60, 30), (30, 255, 200))   # brown / yellow-brown spots
    brown_ratio = (brown.sum() / 255) / leaf_px

    return np.concatenate([colour, lbp_hist, glcm_feats, [green_ratio, brown_ratio]])

print("Extracting features...")
X = np.array([extract_features(preprocess(p)) for p in paths])
print("Feature matrix shape:", X.shape, "(images, features)")

# ---------------------------------------------------------------------
# STEP 4: TRAIN / TEST SPLIT  (80% train, 20% test, same class balance)
# ---------------------------------------------------------------------
idx_train, idx_test = train_test_split(np.arange(len(X)), test_size=0.2,
                                       stratify=labels, random_state=42)
X_train, X_test = X[idx_train], X[idx_test]
y_train, y_test = labels[idx_train], labels[idx_test]
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ---------------------------------------------------------------------
# STEP 5: COMPARE THREE CLASSIFIERS
# ---------------------------------------------------------------------
# StandardScaler puts all features on the same scale (important for SVM / KNN).
models = {
    "SVM (RBF)":     make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "KNN (k=5)":     make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
summary, fitted = {}, {}
for name, m in models.items():
    cv_scores = cross_val_score(m, X_train, y_train, cv=cv)   # 5-fold cross-validation on TRAIN only
    m.fit(X_train, y_train)
    acc = accuracy_score(y_test, m.predict(X_test))           # final check on unseen TEST data
    summary[name] = {"cv_accuracy_mean": float(cv_scores.mean()),
                     "cv_accuracy_std": float(cv_scores.std()),
                     "test_accuracy": float(acc)}
    fitted[name] = m
    print(f"{name:14s} | 5-fold CV: {cv_scores.mean()*100:.1f}% (+/- {cv_scores.std()*100:.1f}) | Test: {acc*100:.1f}%")

# ---------------------------------------------------------------------
# STEP 6: DETAILED REPORT FOR THE BEST MODEL
# ---------------------------------------------------------------------
# Pick the best model using CROSS-VALIDATION accuracy (not the test set), so the
# test set stays a truly unbiased final exam.
best = max(summary, key=lambda k: summary[k]["cv_accuracy_mean"])
pred = fitted[best].predict(X_test)
print(f"\nBest model: {best}")
print(classification_report(y_test, pred, target_names=class_names))
summary["best_model"] = best
summary["classification_report"] = classification_report(y_test, pred, target_names=class_names, output_dict=True)
json.dump(summary, open("results/metrics.json", "w"), indent=2)
joblib.dump({"model": fitted[best], "classes": class_names}, "results/best_model.joblib")

# ---------------------------------------------------------------------
# STEP 7: PLOTS
# ---------------------------------------------------------------------
# Plot 1: confusion matrix
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Greens"); plt.colorbar()
plt.xticks(range(len(class_names)), class_names, rotation=30, ha="right")
plt.yticks(range(len(class_names)), class_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{best} - confusion matrix")
plt.tight_layout(); plt.savefig("results/confusion_matrix.png", dpi=120); plt.close()

# Plot 2: model comparison
names = list(models)
plt.figure(figsize=(6, 4))
plt.bar(names, [summary[n]["test_accuracy"] * 100 for n in names], color=["#4c72b0", "#55a868", "#c44e52"])
plt.ylabel("Test accuracy (%)"); plt.ylim(0, 100); plt.title("Classifier comparison")
plt.tight_layout(); plt.savefig("results/model_comparison.png", dpi=120); plt.close()

# Plot 3: sample predictions (green title = correct, red = wrong)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for ax, i in zip(axes.ravel(), np.random.choice(len(idx_test), 8, replace=False)):
    img = cv2.cvtColor(cv2.imread(paths[idx_test[i]]), cv2.COLOR_BGR2RGB)
    ax.imshow(img); ax.axis("off")
    ok = pred[i] == y_test[i]
    ax.set_title(f"True: {class_names[y_test[i]]}\nPred: {class_names[pred[i]]}",
                 fontsize=9, color="green" if ok else "red")
plt.tight_layout(); plt.savefig("results/sample_predictions.png", dpi=110); plt.close()

# Plot 4: feature importance from Random Forest
rf = fitted["Random Forest"]
fnames = [f"H{i}" for i in range(16)] + [f"S{i}" for i in range(16)] + [f"V{i}" for i in range(16)] \
         + [f"LBP{i}" for i in range(10)] + ["contrast", "homogeneity", "energy", "correlation", "dissimilarity"] \
         + ["green_ratio", "brown_ratio"]
top = np.argsort(rf.feature_importances_)[::-1][:10]
plt.figure(figsize=(7, 4))
plt.barh([fnames[i] for i in top][::-1], rf.feature_importances_[top][::-1], color="#55a868")
plt.title("Top 10 most important features (Random Forest)")
plt.tight_layout(); plt.savefig("results/feature_importance.png", dpi=120); plt.close()
print("Saved metrics, model and plots in results/")
