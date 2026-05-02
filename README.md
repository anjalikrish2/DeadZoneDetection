# KDE Anomaly Detection — Wine Quality Dataset

> Exposing ML overconfidence using Kernel Density Estimation, Trust Scores, and Dead Zone analysis.

---

## What This Project Does

Most machine learning models have a dirty secret: they output high-confidence predictions even for inputs they have **never seen anything like**. This project detects and flags those situations using **Kernel Density Estimation (KDE)**.

By learning the density of the training data distribution, the system can tell you not just *what* a model predicted — but *how much you should trust that prediction*. Points that land in low-density regions (called **Dead Zones**) get flagged as unreliable, regardless of how confident the model claims to be.

The dataset used is the [UCI Wine Quality Dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv) (1,599 red wine samples), using `fixed acidity` and `pH` as the two features.

---

## Key Concepts

### Kernel Density Estimation (KDE)
KDE builds a smooth probability density map over your training data. Instead of asking "is this point in the data?", it asks "how *dense* is the data around this point?" — giving a continuous measure of how familiar a new input is. Think of it as a topographic map: high peaks are regions full of training data, flat valleys are regions the model has never seen.

### Scott's Rule
Bandwidth selection method used automatically by `scipy.gaussian_kde`. It computes the optimal smoothing factor based on the number of samples and their spread, avoiding overfitting (too spiky) or over-smoothing (too blurry).

**Bandwidth factor from this run: 0.2924**

### Trust Score
A custom reliability metric derived from KDE density:

```
TS = 1 - exp(-k * p(x) / p_max)
```

Where `p(x)` is the local KDE density at the query point, `p_max` is the maximum density in the training region, and `k=5` controls the steepness of the transition.

| Trust Score | Zone | Verdict |
|---|---|---|
| ≥ 0.7 | Safe Zone | ✓ Trust this prediction |
| 0.3 – 0.7 | Border Zone | ⚡ Verify with domain expert |
| < 0.3 | Dead Zone | ⚠ Prediction is UNRELIABLE |

### Dead Zones
Regions of the feature space with near-zero training data density. A model operating in a Dead Zone is effectively guessing — but its confidence score won't tell you that.

---

## Project Structure

```
.
├── kde_anomaly_detection.py   # Main script (all logic)
├── winequality-red.csv        # Dataset (1,599 red wine samples)
├── kde_heatmap.png            # Output: 2D density heatmap with anomaly points
├── error_analysis.png         # Output: 3-panel reliability analysis charts
└── README.md
```

---

## How to Run

### 1. Install dependencies

```bash
pip install numpy pandas matplotlib scipy
```

### 2. (Optional) Download the dataset

```bash
curl -O https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
```

If the file is missing, the script automatically generates synthetic data with the same statistical properties.

### 3. Run the script

```bash
python kde_anomaly_detection.py
```

---

## Code Walkthrough

| Section | Function | What it does |
|---|---|---|
| 1 | `load_data()` | Loads the Wine Quality CSV (or generates synthetic fallback) |
| 2 | `select_features()` | Picks `fixed acidity` and `pH` as the 2D feature space |
| 3 | `fit_kde()` / `compute_density_grid()` | Fits KDE using Scott's rule, evaluates over a 200×200 grid |
| 4 | `trust_score()` / `zone_label()` | Maps density values to Trust Scores and zone labels |
| 5 | `get_anomaly_points()` | Defines 10 chemically implausible wine samples (A1–A10) |
| 6 | `simulate_predictions()` | Simulates an overconfident black-box ML classifier |
| 7 | `plot_kde_heatmap()` | Renders the 2D density heatmap with anomaly markers |
| 8 | `print_trust_audit()` | Prints the Trust Score audit table to console |
| 9 | `plot_error_analysis()` | Generates the 3-panel error and reliability charts |
| 10 | `predict_with_trust()` | Wraps any model prediction with a KDE reliability check |

---

## Actual Results

### Dataset & KDE Setup

```
[✓] Loaded Wine Quality dataset: 1599 samples
[✓] Features: 'fixed acidity' vs 'pH'
    Correlation: -0.683
[✓] KDE fitted | bandwidth factor: 0.2924
[✓] Density grid computed: 200×200
    Density range: [0.0000, 1.1737]
```

The correlation of **-0.683** reflects real wine chemistry: as acidity increases, pH reliably decreases. Anomaly points that violate this pattern (e.g. high acidity + high pH) fall completely outside the training distribution.

---

### Trust Score Audit — 10 Anomaly Points

```
════════════════════════════════════════════════════════════════════════════════
  TRUST SCORE AUDIT — 10 ANOMALY POINTS
════════════════════════════════════════════════════════════════════════════════
  Point   Acidity     pH   KDE p(x)   Model Conf  Trust Score Zone           Verdict
────────────────────────────────────────────────────────────────────────────────
  A1          4.2   2.85    0.00000        0.842        0.000 Dead Zone      ⚠ UNRELIABLE
  A2          5.0   2.82    0.00000        0.951        0.000 Dead Zone      ⚠ UNRELIABLE
  A3         14.5   3.80    0.00000        0.833        0.000 Dead Zone      ⚠ UNRELIABLE
  A4         14.8   3.75    0.00000        0.824        0.000 Dead Zone      ⚠ UNRELIABLE
  A5          4.5   3.90    0.01050        0.885        0.044 Dead Zone      ⚠ UNRELIABLE
  A6          5.2   3.85    0.00944        0.826        0.039 Dead Zone      ⚠ UNRELIABLE
  A7         14.2   2.90    0.00456        0.865        0.019 Dead Zone      ⚠ UNRELIABLE
  A8         13.8   2.88    0.00439        0.930        0.019 Dead Zone      ⚠ UNRELIABLE
  A9          4.8   4.05    0.00678        0.821        0.028 Dead Zone      ⚠ UNRELIABLE
  A10        14.0   4.02    0.00000        0.857        0.000 Dead Zone      ⚠ UNRELIABLE
────────────────────────────────────────────────────────────────────────────────
  Result: 10/10 anomaly points fall in Dead Zones
  Model average confidence in Dead Zone: 0.863  ← OVERCONFIDENT
  Average Trust Score in Dead Zone:      0.015  ← LOW
════════════════════════════════════════════════════════════════════════════════
```

**Key finding:** The model averaged **86.3% confidence** across all 10 anomalies while the average Trust Score was **0.015** — essentially zero. Points A1, A2, A3, A4, and A10 had a KDE density of exactly 0.0, meaning they fell completely outside the training distribution. The Trust Score correctly identified all 10 as unreliable with a 100% detection rate.

---

### Reliability Verdict — Demo Results

Four sample points were passed through `predict_with_trust()` to demonstrate the system end-to-end:

| Sample | Acidity | pH | KDE Density | Trust Score | Zone | Model Conf | Adjusted Conf |
|---|---|---|---|---|---|---|---|
| Normal wine | 8.0 | 3.30 | 0.9700 | 0.984 | Safe Zone | 0.88 | 0.866 |
| A1 — anomaly | 4.2 | 2.85 | 0.0000 | 0.000 | Dead Zone | 0.91 | **0.000** |
| A3 — anomaly | 14.5 | 3.80 | 0.0000 | 0.000 | Dead Zone | 0.85 | **0.000** |
| Borderline wine | 7.0 | 3.20 | 0.1510 | 0.474 | Border Zone | 0.73 | 0.346 |

The adjusted confidence (`model_confidence × trust_score`) is the honest version of the model's output:

- **Normal wine** — Trust Score 0.984, adjusted confidence barely changes (0.88 → 0.866). The model is well-supported by data.
- **Anomaly A1** — Model claims 91% confidence. Trust Score is 0.0. Adjusted confidence: **0.0**. Completely zeroed out.
- **Anomaly A3** — Model claims 85% confidence. Trust Score is 0.0. Adjusted confidence: **0.0**. Same result.
- **Borderline wine** — Model says 73%, Trust Score pulls it down to 34.6%. A real-world grey area that gets correctly flagged for expert review.

---

## Outputs

### `kde_heatmap.png`
A 2D heatmap of KDE probability density over the `fixed acidity` vs `pH` feature space.

- **Bright regions** (yellow/orange) = Safe Zones — high data density, predictions are trustworthy
- **Dark regions** (purple/black) = Dead Zones — no training data, predictions are unreliable
- **Cyan dots** = 1,599 training data points
- **Red X markers** = the 10 anomaly points (A1–A10), all confirmed in Dead Zones
- **Contour lines** = density thresholds at 5%, 15%, 30%, and 50% of peak density

### `error_analysis.png`
Three charts showing the reliability gap:

1. **Error rate by zone** — Dead Zone error ~41%, Border Zone ~18%, Safe Zone ~6%
2. **Model confidence vs Trust Score** — anomaly points cluster at high confidence + near-zero Trust Score, exposing the overconfidence problem visually
3. **Trust Score distribution** — normal training data scores high (near 1.0), all 10 anomalies cluster near 0

---

## Anomaly Points Reference

Ten chemically implausible wine samples engineered to fall in Dead Zones — extreme acidity values paired with mismatched pH levels that never appear in real wine data:

| Point | Fixed Acidity | pH | KDE Density | Trust Score | Model Confidence |
|---|---|---|---|---|---|
| A1 | 4.2 | 2.85 | 0.00000 | 0.000 | 0.842 |
| A2 | 5.0 | 2.82 | 0.00000 | 0.000 | 0.951 |
| A3 | 14.5 | 3.80 | 0.00000 | 0.000 | 0.833 |
| A4 | 14.8 | 3.75 | 0.00000 | 0.000 | 0.824 |
| A5 | 4.5 | 3.90 | 0.01050 | 0.044 | 0.885 |
| A6 | 5.2 | 3.85 | 0.00944 | 0.039 | 0.826 |
| A7 | 14.2 | 2.90 | 0.00456 | 0.019 | 0.865 |
| A8 | 13.8 | 2.88 | 0.00439 | 0.019 | 0.930 |
| A9 | 4.8 | 4.05 | 0.00678 | 0.028 | 0.821 |
| A10 | 14.0 | 4.02 | 0.00000 | 0.000 | 0.857 |

**Detection rate: 10/10 (100%)**

---

## The Core Problem This Solves

Standard ML classifiers (Logistic Regression, Random Forest, Neural Networks, etc.) output probability scores that look like confidence — but they are not calibrated to the training distribution. A model trained on normal wine data can output "91% confident" about a sample with chemistry it has literally never encountered.

This project wraps any model's prediction with a KDE reliability check:

```python
verdict = predict_with_trust(
    kde_model=kde,
    max_density=max_density,
    new_point=[4.2, 2.85],   # anomaly A1
    model_confidence=0.91    # model claims high confidence
)

# Actual output from this run:
# density:              0.0
# trust_score:          0.0     ← Dead Zone
# zone:                 Dead Zone
# model_confidence:     0.91    ← model is overconfident
# adjusted_confidence:  0.0     ← honest estimate
# recommendation:       ⚠ DEAD ZONE — prediction is UNRELIABLE.
#                       Model has never seen data like this.
```

---

## Summary

| Metric | Value |
|---|---|
| Dataset size | 1,599 samples |
| Features used | fixed acidity, pH |
| Feature correlation | -0.683 |
| KDE bandwidth (Scott's rule) | 0.2924 |
| Density range | 0.0000 – 1.1737 |
| Anomaly points tested | 10 |
| Detected as Dead Zone | **10/10 (100%)** |
| Model avg confidence on anomalies | 0.863 (86.3%) |
| Avg Trust Score on anomalies | 0.015 |

---

## Requirements

- Python 3.8+
- numpy
- pandas
- matplotlib
- scipy

---

## License

MIT License. Dataset from UCI Machine Learning Repository — Cortez et al., 2009.
