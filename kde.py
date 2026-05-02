"""
KDE Anomaly Detection — Wine Quality Dataset
============================================
Keywords: Kernel Density Estimation, Anomaly Detection, Dead Zones,
          Probability Density, Decision Reliability, Trust Score
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.patches import Patch, Circle
from scipy.stats import gaussian_kde

import warnings
warnings.filterwarnings('ignore')





# ──────────────────────────────────────────────
# 1. LOAD DATASET
# ──────────────────────────────────────────────

def load_data():
    """Load Wine Quality dataset from UCI (or fallback to synthetic)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    try:
        df = pd.read_csv("winequality-red.csv", sep=';')
        print(f"[✓] Loaded Wine Quality dataset: {len(df)} samples")
    except Exception:
        print("[!] Could not fetch dataset — generating synthetic data")
        np.random.seed(42)
        n = 1599
        fixed_acidity = np.random.normal(8.32, 1.74, n).clip(4.6, 15.9)
        pH = -0.68 * (fixed_acidity - 8.32) / 1.74 * 0.15 + \
             np.random.normal(3.311, 0.154, n)
        pH = pH.clip(2.74, 4.01)
        df = pd.DataFrame({'fixed acidity': fixed_acidity, 'pH': pH,
                           'quality': np.random.randint(3, 9, n)})
    return df


# ──────────────────────────────────────────────
# 2. FEATURE SELECTION
# ──────────────────────────────────────────────

def select_features(df):
    """Pick the two most correlated features for 2D visualization."""
    X = df[['fixed acidity', 'pH']].dropna().values
    print(f"[✓] Features: 'fixed acidity' vs 'pH'")
    print(f"    Correlation: {np.corrcoef(X[:,0], X[:,1])[0,1]:.3f}")
    return X


# ──────────────────────────────────────────────
# 3. KDE — KERNEL DENSITY ESTIMATION
# ──────────────────────────────────────────────

def fit_kde(X):
    """
    Fit a 2D Gaussian KDE using Scott's rule for bandwidth selection.
    scipy gaussian_kde works on (2, N) shaped input.
    """
    kde = gaussian_kde(X.T, bw_method='scott')
    print(f"[✓] KDE fitted | bandwidth factor: {kde.factor:.4f}")
    return kde


def compute_density_grid(kde, X, resolution=200):
    """
    Evaluate KDE over a dense grid covering the feature space.
    Returns meshgrid coordinates and density values.
    """
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.05, X[:, 1].max() + 0.05

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution)
    )
    grid_points = np.vstack([xx.ravel(), yy.ravel()])
    zz = kde(grid_points).reshape(xx.shape)

    print(f"[✓] Density grid computed: {resolution}×{resolution}")
    print(f"    Density range: [{zz.min():.4f}, {zz.max():.4f}]")
    return xx, yy, zz


# ──────────────────────────────────────────────
# 4. TRUST SCORE FORMULA
# ──────────────────────────────────────────────

def trust_score(density, max_density, k=5.0):
    """
    Trust Score: maps local KDE density to a [0, 1] reliability score.

        TS = 1 - exp(-k * p(x) / p_max)

    Parameters
    ----------
    density    : float or array — KDE density at query point(s)
    max_density: float — maximum density in training region
    k          : float — sharpness parameter (higher = steeper transition)

    Returns
    -------
    float or array in [0, 1]
    """
    return 1 - np.exp(-k * density / max_density)


def zone_label(ts):
    """Assign zone label based on Trust Score thresholds."""
    if ts < 0.3:
        return "Dead Zone"
    elif ts < 0.7:
        return "Border Zone"
    else:
        return "Safe Zone"


# ──────────────────────────────────────────────
# 5. ANOMALY POINTS — IN DEAD ZONES
# ──────────────────────────────────────────────

def get_anomaly_points():
    """
    10 chemically implausible wine samples — very high/low acidity
    combined with mismatched pH, placing them firmly in Dead Zones.
    """
    anomalies = pd.DataFrame({
        'fixed acidity': [4.2, 5.0, 14.5, 14.8, 4.5, 5.2,
                          14.2, 13.8, 4.8, 14.0],
        'pH':            [2.85, 2.82, 3.80, 3.75, 3.90, 3.85,
                          2.90, 2.88, 4.05, 4.02],
        'label':         [f'A{i+1}' for i in range(10)]
    })
    return anomalies


# ──────────────────────────────────────────────
# 6. SIMULATE MODEL PREDICTIONS
# ──────────────────────────────────────────────

def simulate_predictions(X, anomalies, kde, max_density):
    """
    Simulate a black-box ML classifier that is overconfident everywhere.
    Real models (sklearn LogisticRegression, RandomForest, etc.) do the same.
    Here we fake confidence for illustration, but real usage:
        model.predict_proba(X_test)[:, 1]
    """
    np.random.seed(0)

    # Training set predictions (high confidence in safe zones)
    train_densities = kde(X.T)
    train_ts = trust_score(train_densities, max_density)
    train_model_conf = 0.6 + 0.35 * train_ts + np.random.normal(0, 0.03, len(X))
    train_model_conf = np.clip(train_model_conf, 0.5, 0.99)

    # Anomaly predictions — model overconfident even in dead zones
    anom_pts = anomalies[['fixed acidity', 'pH']].values
    anom_densities = kde(anom_pts.T)
    anom_ts = trust_score(anom_densities, max_density)
    anom_model_conf = np.random.uniform(0.78, 0.96, len(anomalies))  # still high!

    return train_ts, train_model_conf, anom_ts, anom_model_conf, anom_densities


# ──────────────────────────────────────────────
# 7. HEATMAP PLOT
# ──────────────────────────────────────────────

def plot_kde_heatmap(X, xx, yy, zz, anomalies, kde, max_density):
    """
    Plot 2D KDE density heatmap with training data overlay and anomaly points.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor('#0D0D0D')
    ax.set_facecolor('#0D0D0D')

    # ── Heatmap (Inferno colormap = bright safe, dark dead) ──
    im = ax.contourf(xx, yy, zz, levels=80, cmap='inferno', alpha=0.95)
    cbar = plt.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label('Probability Density  p(x)', color='white', fontsize=11)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white')

    # ── Contour boundary lines ──
    cs = ax.contour(xx, yy, zz,
                    levels=[max_density * 0.05, max_density * 0.15,
                            max_density * 0.30, max_density * 0.50],
                    colors=['#FF6B6B', '#FFD93D', '#6BCB77', '#4D96FF'],
                    linewidths=0.8, alpha=0.6)
    ax.clabel(cs, fmt={
        cs.levels[0]: ' 5% ', cs.levels[1]: '15%',
        cs.levels[2]: '30% ', cs.levels[3]: '50%'
    }, colors='white', fontsize=8)

    # ── Training data points ──
    ax.scatter(X[:, 0], X[:, 1], s=8, c='#00E5FF', alpha=0.4,
               linewidths=0, label=f'Training data (n={len(X)})', zorder=3)

    # ── Anomaly points ──
    anom_pts = anomalies[['fixed acidity', 'pH']].values
    ax.scatter(anom_pts[:, 0], anom_pts[:, 1],
               s=120, c='#FF1744', marker='X', zorder=5,
               edgecolors='white', linewidths=0.8, label='Anomaly points (Dead Zone)')

    for _, row in anomalies.iterrows():
        ax.annotate(row['label'],
                    xy=(row['fixed acidity'], row['pH']),
                    xytext=(6, 4), textcoords='offset points',
                    color='white', fontsize=8, fontweight='bold')

    # ── Dead Zone labels ──
    x_min, x_max = xx.min(), xx.max()
    y_min, y_max = yy.min(), yy.max()
    dead_zone_positions = [
        (x_min + 0.3, y_max - 0.05),
        (x_max - 1.5, y_max - 0.05),
        (x_min + 0.3, y_min + 0.03),
        (x_max - 1.5, y_min + 0.03),
    ]
    for dx, dy in dead_zone_positions:
        ax.text(dx, dy, '☠ DEAD\nZONE', color='white', fontsize=8,
                alpha=0.5, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=0.3', fc='#FF1744', alpha=0.2))

    # ── Safe Zone annotation ──
    safe_x, safe_y = X[:, 0].mean(), X[:, 1].mean()
    circle = Circle((safe_x, safe_y), 0.8, fill=False,
                     edgecolor='#FFED6B', linestyle='--', linewidth=1.5, alpha=0.7)
    ax.add_patch(circle)
    ax.text(safe_x, safe_y - 1.0, '✓ SAFE ZONE',
            color='#FFED6B', fontsize=9, ha='center', fontweight='bold')

    # ── Labels & style ──
    ax.set_xlabel('Fixed Acidity (g/dm³)', color='white', fontsize=12)
    ax.set_ylabel('pH', color='white', fontsize=12)
    ax.set_title('KDE Dead Zone Heatmap — Wine Quality Dataset\n'
                 'Bright = Safe Zone (high data support) | Dark = Dead Zone (no data)',
                 color='white', fontsize=13, pad=14)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor('#444')

    legend = ax.legend(facecolor='#1a1a1a', edgecolor='#444',
                       labelcolor='white', fontsize=9, loc='upper right')
    plt.tight_layout()
    plt.savefig('kde_heatmap.png', dpi=150, bbox_inches='tight',
                facecolor='#0D0D0D')
    plt.show()
    print("[✓] Heatmap saved → kde_heatmap.png")


# ──────────────────────────────────────────────
# 8. TRUST AUDIT TABLE
# ──────────────────────────────────────────────

def print_trust_audit(anomalies, anom_densities, anom_ts, anom_model_conf):
    """Print formatted Trust Score audit for all 10 anomaly points."""
    print("\n" + "═" * 80)
    print("  TRUST SCORE AUDIT — 10 ANOMALY POINTS")
    print("═" * 80)
    print(f"  {'Point':<6} {'Acidity':>8} {'pH':>6} {'KDE p(x)':>10} "
          f"{'Model Conf':>12} {'Trust Score':>12} {'Zone':<14} {'Verdict'}")
    print("─" * 80)

    for i, (_, row) in enumerate(anomalies.iterrows()):
        ts = anom_ts[i]
        d  = anom_densities[i]
        mc = anom_model_conf[i]
        zone = zone_label(ts)
        verdict = "⚠ UNRELIABLE" if ts < 0.3 else ("⚡ CAUTION" if ts < 0.7 else "✓ OK")
        print(f"  {row['label']:<6} {row['fixed acidity']:>8.1f} {row['pH']:>6.2f} "
              f"{d:>10.5f} {mc:>12.3f} {ts:>12.3f} {zone:<14} {verdict}")

    print("─" * 80)
    n_dead = sum(1 for ts in anom_ts if ts < 0.3)
    print(f"\n  Result: {n_dead}/10 anomaly points fall in Dead Zones")
    print(f"  Model average confidence in Dead Zone: {anom_model_conf.mean():.3f}  ← OVERCONFIDENT")
    print(f"  Average Trust Score in Dead Zone:      {anom_ts.mean():.3f}  ← LOW")
    print("═" * 80)


# ──────────────────────────────────────────────
# 9. ERROR RATE ANALYSIS PLOT
# ──────────────────────────────────────────────

def plot_error_analysis(X, train_ts, train_model_conf, anom_ts, anom_model_conf):
    """
    Show that error rate is much higher in Dead Zones than Safe Zones.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor('#111')
    for ax in axes:
        ax.set_facecolor('#1a1a1a')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')

    colors = ['#E24B4A', '#EF9F27', '#1D9E75']
    zone_names = ['Dead Zone\n(TS < 0.3)', 'Border Zone\n(0.3–0.7)', 'Safe Zone\n(TS ≥ 0.7)']

    # ── Plot 1: Error rate by zone ──
    # Simulate: errors occur when model confidence > 0.7 but point is in dead zone
    np.random.seed(1)
    all_ts  = np.concatenate([train_ts, anom_ts])
    all_conf = np.concatenate([train_model_conf, anom_model_conf])
    # Simulated ground truth error (higher in dead zones)
    error_prob = np.where(all_ts < 0.3, 0.41,
                 np.where(all_ts < 0.7, 0.18, 0.06))
    errors = np.random.binomial(1, error_prob)

    masks = [all_ts < 0.3, (all_ts >= 0.3) & (all_ts < 0.7), all_ts >= 0.7]
    error_rates = [errors[m].mean() if m.sum() > 0 else 0 for m in masks]
    counts = [m.sum() for m in masks]

    bars = axes[0].bar(zone_names, error_rates, color=colors,
                       edgecolor='#333', linewidth=0.5, width=0.5)
    for bar, rate, n in zip(bars, error_rates, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.01,
                     f'{rate*100:.1f}%\n(n={n})',
                     ha='center', va='bottom', color='white', fontsize=9)
    axes[0].set_ylim(0, 0.6)
    axes[0].set_ylabel('Prediction Error Rate', color='white')
    axes[0].set_title('Error Rate by Density Zone\n(Dead Zones = highest error)',
                      color='white', fontsize=11)
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))

    # ── Plot 2: Model Confidence vs Trust Score (scatter) ──
    sc = axes[1].scatter(train_ts, train_model_conf, s=6, c='#00E5FF',
                         alpha=0.3, label='Training points')
    axes[1].scatter(anom_ts, anom_model_conf, s=80, c='#FF1744',
                    marker='X', zorder=5, edgecolors='white',
                    linewidths=0.5, label='Anomaly points')
    axes[1].axvline(0.3, color='#E24B4A', linestyle='--', linewidth=1,
                    label='Dead threshold (0.3)')
    axes[1].axvline(0.7, color='#1D9E75', linestyle='--', linewidth=1,
                    label='Safe threshold (0.7)')
    axes[1].set_xlabel('Trust Score (KDE-based)', color='white')
    axes[1].set_ylabel('Model Confidence', color='white')
    axes[1].set_title('Model Overconfidence\nin Dead Zones', color='white', fontsize=11)
    axes[1].legend(facecolor='#222', edgecolor='#555', labelcolor='white',
                   fontsize=8, loc='lower right')
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(0.45, 1.02)
    # Shade dead zone
    axes[1].axvspan(-0.02, 0.3, alpha=0.1, color='#E24B4A')
    axes[1].axvspan(0.7, 1.02, alpha=0.1, color='#1D9E75')

    # ── Plot 3: Trust Score distribution histogram ──
    axes[2].hist(train_ts, bins=30, color='#4D96FF', alpha=0.7,
                 edgecolor='none', label='Training points')
    axes[2].hist(anom_ts, bins=10, color='#FF1744', alpha=0.9,
                 edgecolor='white', linewidth=0.5, label='Anomaly points')
    axes[2].axvline(0.3, color='#E24B4A', linestyle='--', linewidth=1.5)
    axes[2].axvline(0.7, color='#1D9E75', linestyle='--', linewidth=1.5)
    axes[2].text(0.15, axes[2].get_ylim()[1]*0.9 if axes[2].get_ylim()[1] > 0 else 5,
                 'Dead', color='#E24B4A', ha='center', fontsize=9)
    axes[2].text(0.85, 5, 'Safe', color='#1D9E75', ha='center', fontsize=9)
    axes[2].set_xlabel('Trust Score', color='white')
    axes[2].set_ylabel('Count', color='white')
    axes[2].set_title('Trust Score Distribution\n(anomalies cluster near 0)',
                      color='white', fontsize=11)
    axes[2].legend(facecolor='#222', edgecolor='#555', labelcolor='white', fontsize=8)

    plt.suptitle('Reliability Analysis — KDE Dead Zone Audit',
                 color='white', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig('error_analysis.png', dpi=150, bbox_inches='tight',
                facecolor='#111')
    plt.show()
    print("[✓] Error analysis saved → error_analysis.png")


# ──────────────────────────────────────────────
# 10. RELIABILITY VERDICT FUNCTION
# ──────────────────────────────────────────────

def predict_with_trust(kde_model, max_density, new_point, model_confidence):
    """
    Wrap any model's prediction with a KDE-based Trust Score.

    Parameters
    ----------
    kde_model       : fitted scipy gaussian_kde
    max_density     : float — max KDE density in training region
    new_point       : array-like [fixed_acidity, pH]
    model_confidence: float — model's raw confidence (e.g. from predict_proba)

    Returns
    -------
    dict with density, trust_score, zone, verdict, adjusted_confidence
    """
    pt = np.array(new_point).reshape(2, 1)
    density = float(kde_model(pt)[0])
    ts = float(trust_score(density, max_density))
    zone = zone_label(ts)

    # Adjusted confidence = model_confidence * trust_score
    adj_conf = model_confidence * ts

    verdict = {
        "density":              round(density, 6),
        "trust_score":          round(ts, 4),
        "zone":                 zone,
        "model_confidence":     round(model_confidence, 4),
        "adjusted_confidence":  round(adj_conf, 4),
        "reliable":             ts >= 0.3,
        "recommendation":       (
            "✓ Trust this prediction."                       if ts >= 0.7 else
            "⚡ Borderline — verify with domain expert."     if ts >= 0.3 else
            "⚠ DEAD ZONE — prediction is UNRELIABLE. "
            "Model has never seen data like this."
        )
    }
    return verdict


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  KDE ANOMALY DETECTION — WINE QUALITY DATASET")
    print("="*60 + "\n")

    # 1. Data
    df = load_data()
    X  = select_features(df)

    # 2. KDE
    kde = fit_kde(X)
    xx, yy, zz = compute_density_grid(kde, X, resolution=200)
    max_density = zz.max()

    # 3. Anomaly points
    anomalies = get_anomaly_points()

    # 4. Simulate model predictions
    (train_ts, train_model_conf,
     anom_ts, anom_model_conf,
     anom_densities) = simulate_predictions(X, anomalies, kde, max_density)

    # 5. Plot heatmap
    plot_kde_heatmap(X, xx, yy, zz, anomalies, kde, max_density)

    # 6. Trust audit table
    print_trust_audit(anomalies, anom_densities, anom_ts, anom_model_conf)

    # 7. Error analysis
    plot_error_analysis(X, train_ts, train_model_conf, anom_ts, anom_model_conf)

    # 8. Live reliability verdict demo
    print("\n" + "═"*60)
    print("  RELIABILITY VERDICT — DEMO")
    print("═"*60)

    demo_points = [
        ([8.0, 3.30], 0.88, "Normal wine (safe zone)"),
        ([4.2, 2.85], 0.91, "A1 — anomaly (dead zone)"),
        ([14.5, 3.80], 0.85, "A3 — anomaly (dead zone)"),
        ([7.0, 3.20], 0.73, "Borderline wine sample"),
    ]

    for pt, conf, desc in demo_points:
        v = predict_with_trust(kde, max_density, pt, conf)
        print(f"\n  Sample: {desc}")
        print(f"  Point:              Acidity={pt[0]}, pH={pt[1]}")
        print(f"  KDE density:        {v['density']}")
        print(f"  Trust Score:        {v['trust_score']}  [{v['zone']}]")
        print(f"  Model confidence:   {v['model_confidence']}")
        print(f"  Adjusted confidence:{v['adjusted_confidence']}")
        print(f"  → {v['recommendation']}")

    print("\n[✓] All done. Outputs: kde_heatmap.png, error_analysis.png\n")



    main()