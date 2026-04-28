"""
SENTINELX Model Trainer v4
============================
Algorithm: Mahalanobis Distance (Ledoit-Wolf) + One-Class SVM ensemble.

v4 key improvements:
  - normalize_kb_samples(): removes incompatible DB samples (log-scaled
    total_keys feat[13] < 30, or raw 25-key short sessions).
  - normalize_ms_samples(): auto-converts old-format (raw integer event_count/
    duration) to log1p scale so all DB samples are comparable.
  - Adaptive threshold buffer: generous with few samples, tightens as n grows.
  - Per-feature statistics saved to calibration for UI display.
  - Adaptive nu for One-Class SVM based on sample count.
"""
import numpy as np
import joblib
import os
import math
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import RobustScaler


MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')


def _model_path(user_id, modality, kind):
    os.makedirs(MODELS_DIR, exist_ok=True)
    return os.path.join(MODELS_DIR, f'{kind}_{user_id}_{modality}.pkl')


# ── Format normalization ──────────────────────────────────────────────────────

def normalize_kb_samples(feature_vectors):
    """
    Normalize ALL keyboard DB samples to a consistent log1p scale for feat[13].

    DB contains 3 groups:
      Group A  feat[13] = 74-107 : old format, raw key count  -> convert to log1p
      Group B  feat[13] = 3.258  : exactly 25 keys (log1p(25)) -> EXCLUDE (too short)
      Group C  feat[13] = 4.1-4.7: new format, log1p(64-109)  -> KEEP as-is

    Critical insight: Group C (feat13 ~ 4.x) represents VALID full-sentence
    samples from the live-keyboard page and MUST be kept. The previous threshold
    (< 30) was incorrectly dropping these.

    Only samples where feat[13] is within a tight band around log1p(25) = 3.258
    are excluded as genuinely too-short 25-key bursts.
    """
    TWENTY_FIVE_KEY_LOG = math.log1p(25.0)  # = 3.2581
    EXCLUDE_TOLERANCE   = 0.05               # band: 3.208 - 3.308

    clean, excluded = [], 0
    for v in feature_vectors:
        if len(v) < 14:
            excluded += 1
            continue
        total_keys = v[13]

        # Drop exact 25-key log-scale bursts (from early training sessions)
        if abs(total_keys - TWENTY_FIVE_KEY_LOG) <= EXCLUDE_TOLERANCE:
            excluded += 1
            continue

        new_v = list(v)
        if total_keys >= 10:
            # Raw integer count -> normalize to log1p scale
            new_v[13] = math.log1p(float(total_keys))
        # else: already log1p scale (feat13 in 3.5-5.0 range) - keep as-is

        clean.append(new_v)
    return clean, excluded


def normalize_ms_samples(feature_vectors):
    """
    Auto-convert old-format mouse samples (raw event_count + raw duration ms)
    to log1p scale so all DB samples are consistent.

    Old format: feat[11] = raw integer (40-110 typical)
                feat[12] = raw ms      (400-3000 typical)
    New format: feat[11] = log1p(n)    (3.7-4.7 typical)
                feat[12] = log1p(ms)   (6.0-8.0 typical)

    Detection: feat[11] > 8 means it is raw format.
    Also rejects: old-format duration > 15000ms (idle-then-click outlier).
    """
    clean, excluded = [], 0
    for v in feature_vectors:
        if len(v) < 13:
            excluded += 1
            continue
        event_count = v[11]
        duration    = v[12]
        if event_count > 8:             # old raw format
            if duration > 15000:        # idle-then-click outlier
                excluded += 1
                continue
            new_v = list(v)
            new_v[11] = math.log1p(float(event_count))
            new_v[12] = math.log1p(float(duration))
            clean.append(new_v)
        else:                           # already log-scale
            if duration > 10.5:         # extreme outlier (> log1p(30000))
                excluded += 1
                continue
            clean.append(v)
    return clean, excluded


# ── Mahalanobis model ─────────────────────────────────────────────────────────

class MahalanobisModel:
    """
    Mahalanobis distance anomaly detector.
    Uses Ledoit-Wolf shrinkage for stable covariance with small samples.
    """
    def __init__(self):
        self.mean_    = None
        self.cov_inv_ = None

    def fit(self, X):
        n, p = X.shape
        self.mean_ = np.mean(X, axis=0)
        cov = np.cov(X.T) if p > 1 else np.array([[np.var(X)]])
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        alpha  = float(np.clip(p / max(n, 1), 0.05, 0.5))
        target = np.eye(p) * np.trace(cov) / p
        cov    = (1 - alpha) * cov + alpha * target
        cov   += np.eye(p) * 1e-4
        try:
            self.cov_inv_ = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            self.cov_inv_ = np.linalg.pinv(cov)
        return self

    def _mahal(self, X):
        diff = X - self.mean_
        return np.array([float(np.sqrt(max(0.0, d @ self.cov_inv_ @ d))) for d in diff])

    def decision_function(self, X):
        return -self._mahal(X)

    def score_samples(self, X):
        return self.decision_function(X)

    def predict(self, X, threshold):
        return np.where(self._mahal(X) <= threshold, 1, -1)


# ── Outlier filter ────────────────────────────────────────────────────────────

def outlier_filter(X, iqr_multiplier=3.0):
    """
    Remove samples that are extreme outliers in any feature.
    IQR method: sample is outlier if any feature > Q3 + k*IQR or < Q1 - k*IQR.
    k=3.0 is conservative (only removes genuine outliers).
    Ensures at least 70% of samples are kept.
    """
    if len(X) < 6:
        return X, np.ones(len(X), dtype=bool)

    Q1  = np.percentile(X, 25, axis=0)
    Q3  = np.percentile(X, 75, axis=0)
    IQR = Q3 - Q1 + 1e-9

    lower = Q1 - iqr_multiplier * IQR
    upper = Q3 + iqr_multiplier * IQR
    mask  = np.all((X >= lower) & (X <= upper), axis=1)

    if mask.sum() < max(5, int(0.7 * len(X))):
        mask = np.all((X >= Q1 - 5 * IQR) & (X <= Q3 + 5 * IQR), axis=1)
        if mask.sum() < 5:
            return X, np.ones(len(X), dtype=bool)

    return X[mask], mask


# ── Main training function ────────────────────────────────────────────────────

def train_model(user_id, modality, feature_vectors):
    """
    Train Mahalanobis + One-Class SVM ensemble.

    1. Normalize format: detect/fix mixed-scale DB samples.
    2. Validate dimensionality.
    3. Filter statistical outliers (IQR k=3.0).
    4. RobustScaler.
    5. MahalanobisModel.
    6. Adaptive threshold (generous for small n, tightens as n grows).
    7. Save calibration + per-feature stats.
    8. One-Class SVM (adaptive nu).
    9. Return metrics.
    """
    # Step 1: format normalization
    if modality == 'keyboard':
        normalized, n_excluded_fmt = normalize_kb_samples(feature_vectors)
    else:
        normalized, n_excluded_fmt = normalize_ms_samples(feature_vectors)

    if len(normalized) < 5:
        return {
            'error': (
                f'Not enough valid samples after format normalization '
                f'(kept {len(normalized)}, excluded {n_excluded_fmt} incompatible). '
                'Please collect new data from /train.'
            )
        }

    # Step 2: dimensionality consistency
    dims = [len(v) for v in normalized]
    most_common_dim = max(set(dims), key=dims.count)
    clean_vecs = [v for v in normalized if len(v) == most_common_dim]
    X_raw = np.array(clean_vecs, dtype=float)

    if X_raw.shape[0] < 5:
        return {'error': f'Not enough samples with consistent {most_common_dim} features'}

    # Step 3: outlier filter
    X_filtered, mask = outlier_filter(X_raw, iqr_multiplier=3.0)
    n_removed = int((~mask).sum())

    # Step 4: scale
    scaler   = RobustScaler()
    X_scaled = scaler.fit_transform(X_filtered)

    # Step 5: fit Mahalanobis
    model = MahalanobisModel()
    model.fit(X_scaled)

    # Step 6: adaptive threshold
    # Buffer factor: 2.5 with 5 samples, approaches 1.6 with 80+ samples
    n_clean     = len(X_filtered)
    train_dists = model._mahal(X_scaled)
    p95         = float(np.percentile(train_dists, 95))
    mean_d      = float(np.mean(train_dists))
    buf         = float(np.clip(2.5 - 0.01 * (n_clean - 5), 1.6, 2.5))
    threshold   = max(p95 * buf, mean_d * (buf + 0.3))

    # Step 7: calibration + per-feature stats
    feat_means = [float(np.mean(X_filtered[:, i])) for i in range(X_filtered.shape[1])]
    feat_stds  = [float(np.std(X_filtered[:, i])) + 1e-9 for i in range(X_filtered.shape[1])]
    train_scores = -train_dists
    calibration  = {
        'mean':              float(np.mean(train_scores)),
        'std':               float(np.std(train_scores)) + 1e-9,
        'p25':               float(np.percentile(train_scores, 25)),
        'p75':               float(np.percentile(train_scores, 75)),
        'threshold':         threshold,
        'dist_mean':         float(np.mean(train_dists)),
        'dist_std':          float(np.std(train_dists)) + 1e-9,
        'n_samples':         n_clean,
        'n_removed':         n_removed,
        'n_excluded_format': n_excluded_fmt,
        'feature_dim':       most_common_dim,
        'feat_means':        feat_means,
        'feat_stds':         feat_stds,
        'buf_factor':        round(buf, 3),
    }

    # Step 8: One-Class SVM — adaptive nu
    nu  = float(np.clip(0.02 + 0.003 * (n_clean - 5), 0.02, 0.10))
    svm = OneClassSVM(nu=nu, kernel='rbf', gamma='scale')
    svm.fit(X_scaled)

    # Save
    joblib.dump(model,       _model_path(user_id, modality, 'iso'))
    joblib.dump(svm,         _model_path(user_id, modality, 'svm'))
    joblib.dump(scaler,      _model_path(user_id, modality, 'scaler'))
    joblib.dump(calibration, _model_path(user_id, modality, 'calibration'))

    # Step 9: metrics
    train_preds = model.predict(X_scaled, threshold)
    train_acc   = float(np.mean(train_preds == 1))

    rng         = np.random.RandomState(0)
    noisy       = X_scaled + rng.normal(0, 2.0, X_scaled.shape)
    fpr         = float(np.mean(model.predict(noisy, threshold) == 1))

    cv_accs = []
    for seed in range(5):
        rng2 = np.random.RandomState(seed)
        idx  = rng2.choice(n_clean, size=n_clean, replace=True)
        m2   = MahalanobisModel()
        m2.fit(X_scaled[idx])
        d2   = m2._mahal(X_scaled[idx])
        t2   = max(float(np.percentile(d2, 95)) * buf,
                   float(np.mean(d2)) * (buf + 0.3))
        cv_accs.append(float(np.mean(m2.predict(X_scaled, t2) == 1)))

    return {
        'training_accuracy':       round(train_acc * 100, 1),
        'cv_score':                round(float(np.mean(cv_accs)) * 100, 1),
        'fpr':                     round(fpr * 100, 1),
        'feature_dims':            most_common_dim,
        'samples_used':            n_clean,
        'samples_removed':         n_removed,
        'samples_excluded_format': n_excluded_fmt,
        'algorithm':               'Mahalanobis + OC-SVM (adaptive)',
        'threshold':               round(threshold, 3),
        'buf_factor':              round(buf, 3),
        'nu':                      round(nu, 4),
    }


def model_exists(user_id, modality):
    return os.path.exists(_model_path(user_id, modality, 'iso'))


def load_model(user_id, modality):
    model  = joblib.load(_model_path(user_id, modality, 'iso'))
    svm    = joblib.load(_model_path(user_id, modality, 'svm'))
    scaler = joblib.load(_model_path(user_id, modality, 'scaler'))
    return model, svm, scaler