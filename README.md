# Age Group Classification from Arterial Waveforms: Technical Report

## Problem Statement
Classify subjects into 6 age groups (20s-70s) using aortic and brachial pressure waveforms (336 timepoints @ 500Hz, 3499 training samples).

---

## Executive Summary

**Final Result:** Combined LightGBM + LSTM + KNN stacking achieves **71.13% accuracy** on 6-class age group classification.

| Model | Accuracy | Notes |
|-------|----------|-------|
| LSTM (base) | 48.21% | Temporal patterns, lowest individual accuracy |
| KNN (base) | 60.30% | Instance-based learning, competitive performance |
| LightGBM (base) | 63.68% | Best individual model, feature-based |
| Simple Average | 65.42% | Baseline ensemble (equal weights) |
| **Stacking (3 models)** | **71.13%** | Meta-learning optimal combination |

**Key Findings:**
- Stacking improves ~7.5% over best base model (LightGBM)
- Stacking improves ~5.7% over simple averaging
- Model diversity crucial: three different learning paradigms provide complementary signals
- Age groups 40s-50s most confused (adjacent classes, ~55% accuracy)
- Age groups 20s, 30s, 70s perform best (~80-90% accuracy)

**Per-Class Performance (Stacked Ensemble):**
- 20s: 88% precision, 88% recall
- 30s: 86% precision, 89% recall
- 40s: 58% precision, 56% recall (most challenging)
- 50s: 54% precision, 55% recall (most challenging)
- 60s: 60% precision, 58% recall
- 70s: 79% precision, 79% recall

**Success Factors:**
1. Signal preprocessing: Iterative Savitzky-Golay filtering critical for all models
2. Domain-informed feature engineering: 42 engineered features capture waveform morphology
3. Combined feature sets: Models use 714 total features (42 engineered + 672 SG-filtered signals)
4. Model diversity: Three different learning paradigms provide complementary predictions
5. Proper stacking: Out-of-fold predictions prevent data leakage, meta-model learns optimal combination

---

## Methodology

### 1. Data Preprocessing

**Signal Filtering:**
- Applied iterative Savitzky-Golay filter (5 iterations, window=31, polyorder=3)
- Removes high-frequency noise while preserving waveform morphology
- Critical for accurate feature extraction: enables reliable peak detection (systolic peak location, height, FWHM), stable first/second derivative calculations (upstroke velocity, curvature), and morphological feature computation (sharpness, 7-point neighborhood analysis) used by LightGBM; also improves temporal pattern recognition for LSTM and distance-based similarity matching for KNN by reducing noise artifacts that would otherwise corrupt feature vectors and distance metrics

**Normalization:**
- Min-max normalization per sample (0-1 range) for LSTM
- Z-score normalization for KNN (critical for distance-based methods)
- Ensures consistent scale across subjects

---

### 2. Feature Engineering

**Per-Signal Features (19 per signal):**
- **Peak characteristics:** Height (h1), time to peak (t1), location (normalized), width (FWHM), sharpness (2nd derivative)
- **7-point neighborhood:** Peak values at offsets -6, -4, -2, 0, 2, 4, 6 around systolic peak
- **Statistical:** Mean, std, max amplitude, pulse pressure
- **Derivative features:** Max, mean absolute, std of first derivative
- **Curvature features:** Mean, max, and curvature at peak (from 2nd derivative)
- **Temporal:** Upstroke velocity (first 0.1 seconds)
- **Shape:** Skewness, kurtosis
- **Physiological:** Energy, RMS, zero-crossing rate
- **Frequency domain:** VLF (0.5-1.5 Hz), LF (1.5-3.5 Hz), MF (3.5-6 Hz), HF (6-10 Hz) power ratios

**Cross-Signal Features (4 features):**
- Pressure amplification (brachial - aortic)
- Peak sharpness difference
- HF power difference
- Pulse pressure ratio

**Total Engineered Features:** 19 features × 2 signals + 4 cross-features = **42 engineered features**

<img width="1244" height="636" alt="image" src="https://github.com/user-attachments/assets/e09af0ee-5a9a-4d58-8536-efa6d91f5a30" />

---

### 3. Base Models

#### **Model 1: LightGBM (Tree-based)**
- **Input:** Engineered features + SG-filtered signals (714 total: 42 engineered + 672 SG-filtered)
- **Architecture:** Gradient boosting with early stopping
- **Hyperparameters:**
  - Trees: 900 (with early stopping)
  - Max depth: 11, Leaves: 105
  - Learning rate: 0.012
  - L1/L2 regularization: ~0 (minimal regularization)
  - Feature fraction: 0.93, Bagging fraction: 0.74
- **Performance:** 63.68% accuracy (5-fold CV)
- **Strength:** Captures non-linear feature interactions and domain-informed patterns; uses both engineered features and raw filtered signals

#### **Model 2: Bidirectional LSTM (Neural Network)**
- **Input:** Raw waveforms (336 × 2)
- **Architecture:**
  - BiLSTM (64 units) → Dropout (0.4)
  - BiLSTM (32 units) → Dropout (0.4)
  - Dense (128) → BatchNorm → Dropout (0.5)
  - Dense (64) → Dropout (0.3)
  - Softmax (6 classes)
- **Performance:** 48.21% accuracy (5-fold CV)
- **Strength:** Learns temporal patterns from raw sequential data

#### **Model 3: K-Nearest Neighbors (Instance-based)**
- **Input:** Engineered features + SG-filtered signals (714 total: 42 engineered + 672 SG-filtered)
- **Architecture:** Distance-based classification
- **Hyperparameters:**
  - n_neighbors: 5
  - weights: distance (inverse distance weighting)
  - metric: euclidean
  - Feature scaling: Z-score normalization (critical for distance metrics)
- **Performance:** 60.30% accuracy (5-fold CV)
- **Strength:** Instance-based learning captures local patterns and provides complementary error patterns to tree-based and deep learning models

**Model Diversity Analysis:**
- Different learning paradigms: gradient boosting (LightGBM), deep learning (LSTM), instance-based (KNN)
- Complementary strengths: LightGBM excels at feature interactions, LSTM captures temporal dynamics, KNN finds local similarity patterns
- Per-class performance varies: Different models excel at different age groups (e.g., LSTM strong on 20s, LightGBM strong on 30s, KNN strong on 20s and 70s)

---

### 4. Ensemble Strategy: Stacking

**Why Stacking?**
- Three models make different types of errors (complementary error patterns)
- LightGBM: Strong on feature-based patterns (63.68% accuracy)
- LSTM: Captures temporal dynamics (48.21% accuracy)
- KNN: Instance-based local patterns (60.30% accuracy)
- Simple averaging achieves 65.42% accuracy, but meta-learning can optimize combination weights
- Model diversity more important than individual model strength

**Stacking Architecture:**

```
Layer 1 (Base Models):
├─ LightGBM → Out-of-fold predictions (6 probabilities)
├─ LSTM     → Out-of-fold predictions (6 probabilities)
└─ KNN      → Out-of-fold predictions (6 probabilities)

Layer 2 (Meta-Model):
└─ LightGBM → Final predictions (31 stacking features)
```

**Stacking Features (31 total):**
- Raw probabilities: 18 (6 classes × 3 models)
- Confidence scores: 3 (max probability per model)
- Agreement features: 4 (pairwise agreement: LSTM-LightGBM, LSTM-KNN, LightGBM-KNN, all agree)
- Entropy: 3 (prediction uncertainty per model)
- Top predictions: 3 (predicted class per model)

**Meta-Model Configuration:**
- Model: LightGBM (conservative parameters to prevent overfitting)
- Learning rate: 0.01
- Max depth: 4 (shallow trees)
- Regularization: L1=0.1, L2=0.1
- Early stopping: 50 rounds patience

**Out-of-Fold Predictions:**
- 5-fold stratified cross-validation
- Each validation fold prediction is made by model trained on other 4 folds
- Prevents data leakage during meta-model training
- Same fold structure used across all base models for consistency

**Feature Importance Insights:**
- LightGBM probabilities most important (41.9% of total importance)
- KNN probabilities second (33.5% of total importance)
- LSTM probabilities contribute (24.6% of total importance)
- Meta-model learns to weight models differently based on prediction confidence and agreement

---

## Detailed Results

**Cross-signal features (pressure amplification) highly predictive**

---

## Error Analysis Insights

**Confusion Patterns:**
- Adjacent age groups most confused (30s↔40s, 40s↔50s, 50s↔60s)
- Reflects biological reality: gradual arterial aging process
- Extreme age groups (20s, 70s) easier to distinguish

**Model Agreement:**
- Pairwise agreement rates: ~60-65% between any two models
- All three models agree: ~40-45% of samples
- Moderate agreement indicates complementary error patterns (good for ensemble)
- When all models agree, accuracy is very high (>90%)

**Sample Difficulty:**
- ~10-15% samples misclassified by all three models ("impossible" samples)
- Likely mislabeled or borderline cases (e.g., 29 years old labeled as 20s)
- These samples may represent measurement artifacts or true edge cases

**Model-Specific Strengths:**
- LSTM: Strong on 20s (74% accuracy) and 70s (63% accuracy)
- LightGBM: Strong across all classes, best on 20s (88%) and 30s (82%)
- KNN: Strong on 20s (87%) and 70s (67%), competitive on 30s (78%)

---

## Why Accuracy May Be Limited

The correlation between chronological age and cardiovascular health is not perfect. Lifestyle factors (exercise, diet, smoking, genetics, medical conditions) can cause individuals to have arterial waveforms that don't match their age group. For example, a highly active 50-year-old may have waveforms similar to a sedentary 30-year-old.

The confusion matrix supports this: most misclassifications occur between **adjacent age groups** (30s↔40s, 40s↔50s, 50s↔60s), indicating that arterial aging is gradual and lifestyle factors create natural overlap between age groups. The 71.13% accuracy reflects this biological and lifestyle variability.


<img width="620" height="562" alt="image" src="https://github.com/user-attachments/assets/7601c478-35f7-4254-bcbf-5152f1edcaa7" />

---

## Limitations & Future Work

**Limitations:**
1. Dataset size: 3499 samples may limit deep learning performance (LSTM underperforms)
2. Class imbalance: Relatively balanced, but middle age groups (40s-50s) harder to distinguish
3. Adjacent class confusion: Hard to distinguish 30s from 40s, 50s from 60s
4. KNN scalability: Distance computation becomes expensive with larger datasets

**Potential Improvements:**
1. Ordinal regression (exploit age ordering: 20s < 30s < ...)
2. Hierarchical classification (young vs old → fine-grained)
3. Data augmentation (time warping, noise injection, especially for LSTM)
4. Hyperparameter optimization (Optuna/Bayesian for all models)
5. More training data for deep learning models
6. Feature selection for KNN (reduce dimensionality while preserving signal)
7. Different meta-models (XGBoost, Neural Network, or weighted voting)
8. Multi-level stacking (stack multiple meta-models)

---

## Conclusion

Combined LightGBM + LSTM + KNN stacking achieves **71.13% accuracy** on 6-class age group classification from arterial waveforms. The ensemble leverages complementary strengths: LightGBM's feature interaction learning (63.68%), LSTM's temporal pattern recognition (48.21%), and KNN's instance-based local similarity matching (60.30%). 

Key success factors:
1. **Signal preprocessing**: Iterative Savitzky-Golay filtering critical for all models
2. **Domain-informed feature engineering**: 42 engineered features capture waveform morphology
3. **Combined feature sets**: Models use 714 total features (42 engineered + 672 SG-filtered signals)
4. **Model diversity**: Three different learning paradigms provide complementary predictions
5. **Proper stacking**: Out-of-fold predictions prevent data leakage, meta-model learns optimal combination
6. **Feature importance**: Meta-model weights LightGBM most (41.9%), KNN second (33.5%), LSTM third (24.6%)

The stacking ensemble demonstrates that combining diverse models with different learning paradigms can significantly outperform individual models, achieving a 7.5% improvement over the best base model and a 5.7% improvement over simple averaging.
