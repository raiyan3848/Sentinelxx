import numpy as np
import joblib
import os
from model_trainer import load_model, model_exists, _model_path

_trust_history = {}
_SMOOTH_WINDOW = 3


def _smooth(user_id, modality, score):
    key = (user_id, modality)
    hist = _trust_history.setdefault(key, [])
    hist.append(score)
    if len(hist) > _SMOOTH_WINDOW:
        hist.pop(0)
    return float(np.mean(hist))


def predict(user_id, features, modality):
    """
    Mahalanobis-based trust score.

    Maps Mahalanobis distance to 0-1 trust:
    - dist = 0 (at centroid) → trust ~1.0
    - dist = dist_mean (average training distance) → trust ~0.85
    - dist = threshold (95th percentile * 1.5) → trust ~0.50
    - dist >> threshold → trust → 0 (anomaly)

    Uses ratio: trust = exp(-k * dist / threshold)
    where k is tuned so dist=threshold → trust=0.5
    i.e. k = ln(2) ≈ 0.693
    """
    if not model_exists(user_id, modality):
        return None

    X = np.array(features, dtype=float).reshape(1, -1)
    model, svm, scaler = load_model(user_id, modality)
    X_scaled = scaler.transform(X)

    # Mahalanobis distance (lower = more normal)
    dist = float(model._mahal(X_scaled)[0])

    # Load calibration
    cal_path = _model_path(user_id, modality, 'calibration')
    cal = joblib.load(cal_path) if os.path.exists(cal_path) else None

    if cal is not None:
        threshold = cal['threshold']
        dist_mean = cal['dist_mean']

        # Normalized distance: 0 = perfect, 1 = at threshold, >1 = anomaly
        norm_dist = dist / (threshold + 1e-9)

        # Exponential decay: trust = exp(-ln(2) * norm_dist)
        # at norm_dist=0 → 1.0, at norm_dist=1 → 0.5, at norm_dist=2 → 0.25
        k = np.log(2.0)  # ~0.693
        raw_trust = float(np.exp(-k * norm_dist))
    else:
        raw_trust = float(np.exp(-0.5 * dist))

    # SVM soft penalty: -8% if SVM also flags
    try:
        if int(svm.predict(X_scaled)[0]) == -1:
            raw_trust *= 0.92
    except Exception:
        pass

    raw_trust = float(np.clip(raw_trust, 0.0, 1.0))

    # Temporal smoothing
    trust = _smooth(user_id, modality, raw_trust)

    # Feature deviations for display
    feature_names = (
        ['dwell_mean', 'dwell_std', 'dwell_median', 'dwell_iqr',
         'flight_mean', 'flight_std', 'flight_median',
         'typing_speed', 'error_rate', 'rhythm_cv',
         'digraph_th', 'digraph_er', 'accel', 'total_keys']
        if modality == 'keyboard' else
        ['vel_mean', 'vel_std', 'vel_skew', 'vel_kurt',
         'path_efficiency', 'smoothness', 'dir_changes',
         'click_precision', 'pauses', 'micro_moves',
         'approach_speed', 'event_count', 'duration']
    )
    deviations = {}
    for i, name in enumerate(feature_names[:len(features)]):
        if i < X_scaled.shape[1]:
            deviations[name] = round(abs(float(X_scaled[0][i])), 2)

    if trust >= 0.72:
        verdict = 'NORMAL'
        factors = ['behavior_consistent', f'{modality}_rhythm_match', 'pattern_verified']
    elif trust >= 0.45:
        verdict = 'UNCERTAIN'
        top_devs = sorted(deviations.items(), key=lambda x: x[1], reverse=True)[:3]
        factors = ['minor_deviations'] + [f'{k}_slightly_off' for k, v in top_devs if v > 1.0]
    else:
        verdict = 'ANOMALY'
        top_devs = sorted(deviations.items(), key=lambda x: x[1], reverse=True)[:3]
        factors = ['significant_deviation', 'pattern_mismatch'] + [f'{k}_anomalous' for k, v in top_devs if v > 2.0]

    return {
        'trust_score': round(trust, 4),
        'raw_trust':   round(raw_trust, 4),
        'confidence':  round(min(1.0, trust + 0.03), 4),
        'verdict':     verdict,
        'modality':    modality,
        'details': {
            'mahal_distance': round(dist, 3),
            'threshold':      round(cal['threshold'], 3) if cal else None,
            'norm_dist':      round(dist / (cal['threshold'] + 1e-9), 3) if cal else None,
            'feature_deviations': deviations,
            'decision_factors':   factors,
        }
    }