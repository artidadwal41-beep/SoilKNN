# Soil Fertility & Crop Recommendation using KNN

A machine learning project that recommends the most suitable crop for a field from its soil nutrients and climate conditions, using the **K-Nearest Neighbors (KNN)** classifier.

**Presented by:** Arti

---

## Project Overview

Every crop has different growing needs. This project trains a supervised, multi-class classifier that learns from labelled examples and predicts one of **22 crops** from 7 measured features.

| Item | Details |
|---|---|
| Task | Multi-class classification (22 crops) |
| Algorithm | K-Nearest Neighbors (KNN) |
| Language | Python 3 (Google Colab) |
| Libraries | pandas, numpy, matplotlib, seaborn, scikit-learn |

> **Scope note:** the dataset predicts crop labels only. It has no separate fertile / infertile target, so fertility is not predicted directly.

---

## Dataset

File: `Crop_recommendation.csv` (Kaggle: *Crop Recommendation Dataset*)

- **2,200** records, **8** columns
- No missing values, no duplicate rows
- 22 crops with exactly **100 records each** (balanced classes)
- All 7 features are numeric, so no encoding is needed

| Column | Meaning | Range |
|---|---|---|
| N | Nitrogen in soil | 0 - 140 |
| P | Phosphorus in soil | 5 - 145 |
| K | Potassium in soil | 5 - 205 |
| temperature | Air temperature (°C) | 8.8 - 43.7 |
| humidity | Relative humidity (%) | 14.3 - 100 |
| ph | Soil pH value | 3.5 - 9.9 |
| rainfall | Rainfall (mm) | 20.2 - 298.6 |
| label | Crop name (target) | 22 crops |

---

## Methodology

1. **Train-test split:** stratified 80:20, `random_state=42` (1,760 train / 440 test; 80 / 20 per crop).
2. **EDA:** correlation heatmap, class balance, nitrogen by crop, feature distributions.
3. **Feature scaling:** `StandardScaler` inside a `Pipeline`, fitted on training data only (no data leakage). KNN is distance-based, so features like rainfall (range ~278) would otherwise dominate pH (range ~6).
4. **Tuning:** `GridSearchCV` with 5-fold stratified cross-validation (shuffle, `random_state=42`) on the training set only.
   - K: 1 to 25
   - Weights: uniform, distance
   - Metric: euclidean, manhattan
   - 25 x 2 x 2 = 100 combinations
5. **Evaluation:** on the unseen 20% test set.

**Best model:** `K = 4`, `weights = distance`, `metric = manhattan`

---

## Results

Evaluated on the 440-sample test set:

| Metric | Score |
|---|---|
| Accuracy | **97.95%** |
| Precision (weighted) | 97.98% |
| Recall (weighted) | 97.95% |
| F1-score (weighted) | 97.94% |
| 5-fold CV accuracy | 97.67% |
| Wrong predictions | 9 of 440 |

- 10 of 22 crops scored a perfect F1: apple, banana, chickpea, coconut, coffee, grapes, mungbean, muskmelon, papaya, watermelon.
- **Mothbeans** is the hardest crop (F1 = 89.5%), confused with mango, lentil and blackgram because their nutrient levels are similar.
- The CV score (97.67%) is close to the test score, so the model is not overfitting.
- For comparison, an earlier SVM model scored 99.09% on the same split. KNN is slightly less accurate but simpler and easier to explain.

---

## Graphs Produced

- Correlation heatmap (strongest pair: P and K, 0.74)
- Records per crop and nitrogen level by crop
- Feature distributions
- Before / after scaling comparison
- 2D KNN illustration (new point and its 4 nearest neighbours)
- Accuracy vs K, and weights + metric comparison
- Performance metrics bar chart
- Confusion matrix and per-crop F1-score

---

## How to Run

### Google Colab

1. Open `Soil_Fertility_Crop_Recommendation_KNN.ipynb` in [Google Colab](https://colab.research.google.com).
2. Upload `Crop_recommendation.csv` to your Google Drive (or use the upload prompt).
3. If using Drive, update the path in the data loading cell:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   df = pd.read_csv("/content/drive/MyDrive/Crop_recommendation.csv")
   ```
4. Run **Runtime > Run all**.

### Local

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Soil_Fertility_Crop_Recommendation_KNN.ipynb
```

---

## Predict for a New Field

```python
new_field = pd.DataFrame([[90, 42, 43, 20.9, 82.0, 6.5, 202.9]],
                         columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
print(best_model.predict(new_field)[0])   # -> rice
```

---

## Project Structure

```
.
├── Soil_Fertility_Crop_Recommendation_KNN.ipynb   # Main notebook
├── Crop_recommendation.csv                        # Dataset
└── README.md
```

---

## Future Scope

- Validate on soil and weather readings collected from real farms
- Compare with Random Forest and gradient boosting
- Test on data from different seasons and locations
- Build a simple web app where a farmer enters soil values and gets a crop suggestion
- Add a fertility label if a verified fertility dataset becomes available

---

## Author

**Arti**
