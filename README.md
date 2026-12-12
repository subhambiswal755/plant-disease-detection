# 🍅 Plant Disease Detection (Image Processing + Machine Learning)

Classifies a tomato-leaf photo as **Healthy**, **Early Blight**, **Late Blight** or **Leaf Mold**.

## How it works
```
Image → resize + blur → feature extraction → classifier → disease label
```
| Step | What I did |
|------|-----------|
| Pre-processing | Resize to 128×128, Gaussian blur (noise removal) using OpenCV |
| Colour features | 16-bin HSV histograms (Hue/Saturation/Value) |
| Texture features | LBP histogram + GLCM (contrast, homogeneity, energy, correlation, dissimilarity) |
| Lesion features | Green-pixel ratio and brown-pixel ratio found by colour segmentation |
| Models | SVM (RBF), Random Forest, KNN – compared with 5-fold cross-validation |

## Dataset
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) (public). I used **120 images per class × 4 classes = 480 images** (already inside `data/`). Split: 80 % train / 20 % test (stratified).

## Results (real output from `results/run_log.txt`)
| Model | 5-fold CV accuracy | Test accuracy |
|-------|-------------------|---------------|
| **SVM (RBF)** (selected by CV) | 91.1 % ± 1.8 | 91.7 % |
| Random Forest | 90.1 % ± 3.7 | 94.8 % |
| KNN (k=5) | 85.7 % ± 4.1 | 88.5 % |

The test set has only 96 images, so differences of a few % are within noise – cross-validation is the more reliable number. Plots are in `results/` (confusion matrix, model comparison, sample predictions, feature importance).

## Run it
```bash
pip install -r requirements.txt
python plant_disease_detection.py
```

## Limitations / future work
- Small subset (480 images, 4 classes); PlantVillage photos have plain backgrounds, so real field photos would be harder.
- Hand-crafted features were used; a **CNN / transfer learning (e.g. MobileNet)** on the full dataset would likely be more accurate.
- Late Blight vs Early Blight is the most confused pair.
