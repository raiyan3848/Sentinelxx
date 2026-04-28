import numpy as np
from scipy import stats


def extract_keyboard_features(events):
    """
    events: list of {key, downTime, upTime} dicts (timestamps in ms)
    Returns a 14-dim feature vector or None if insufficient data.

    Key fixes:
    - Negative flight times (key overlap) are clipped to 0, not included as-is
    - total_keys is log-scaled so 25 vs 30 keys doesn't look like a huge feature difference
    - digraph fallback uses flight_mean instead of 0
    """
    if not events or len(events) < 5:
        return None

    dwell_times = []
    flight_times = []
    backspace_count = 0
    total_keys = len(events)

    for i, ev in enumerate(events):
        dwell = ev['upTime'] - ev['downTime']
        if 0 < dwell < 2000:   # ignore implausible values (>2s dwell)
            dwell_times.append(dwell)
        if ev['key'] == 'Backspace':
            backspace_count += 1
        if i > 0:
            flight = ev['downTime'] - events[i-1]['upTime']
            # Negative flight = key overlap (fast typist), clip to 0
            flight_times.append(max(0.0, flight))

    if len(dwell_times) < 3:
        return None

    dwell_arr = np.array(dwell_times)
    flight_arr = np.array(flight_times) if flight_times else np.array([0.0])

    # ── Dwell features ──
    dwell_mean   = float(np.mean(dwell_arr))
    dwell_std    = float(np.std(dwell_arr)) + 1e-9
    dwell_median = float(np.median(dwell_arr))
    dwell_iqr    = float(np.percentile(dwell_arr, 75) - np.percentile(dwell_arr, 25))

    # ── Flight features ──
    flight_mean   = float(np.mean(flight_arr))
    flight_std    = float(np.std(flight_arr)) + 1e-9
    flight_median = float(np.median(flight_arr))

    # ── Typing speed ──
    total_duration_s = (events[-1]['upTime'] - events[0]['downTime']) / 1000.0
    typing_speed = total_keys / total_duration_s if total_duration_s > 0 else 0.0

    # ── Error rate ──
    error_rate = backspace_count / total_keys if total_keys > 0 else 0.0

    # ── Rhythm (coefficient of variation) ──
    rhythm_cv = dwell_std / dwell_mean if dwell_mean > 0 else 0.0

    # ── Digraph latency ──
    digraph_pairs = {'t-h': [], 'e-r': [], 'i-n': [], 'a-n': []}
    for i in range(1, len(events)):
        pair = events[i-1]['key'].lower() + '-' + events[i]['key'].lower()
        if pair in digraph_pairs and (i - 1) < len(flight_times):
            digraph_pairs[pair].append(flight_times[i-1])

    # Fallback to flight_mean if pair never appeared (common for short samples)
    digraph_th = float(np.mean(digraph_pairs['t-h'])) if digraph_pairs['t-h'] else flight_mean
    digraph_er = float(np.mean(digraph_pairs['e-r'])) if digraph_pairs['e-r'] else flight_mean

    # ── Acceleration (jerk proxy) ──
    if len(dwell_arr) >= 3:
        accel = float(np.std(np.diff(dwell_arr)))
    else:
        accel = 0.0

    # ── Log-scale total_keys so sample size variation isn't a huge feature ──
    log_keys = float(np.log1p(total_keys))

    return [
        dwell_mean, dwell_std, dwell_median, dwell_iqr,
        flight_mean, flight_std, flight_median,
        typing_speed, error_rate, rhythm_cv,
        digraph_th, digraph_er, accel,
        log_keys
    ]


def extract_mouse_features(events, target_x, target_y):
    """
    events: list of {x, y, t} dicts (t in ms)
    target_x, target_y: click target position in pixels

    Key fixes:
    - click_precision is log-scaled (log1p(pixels)) so 5px vs 15px isn't huge
    - smoothness is clipped to prevent inf values
    - vel_skew/kurt are clipped to [-5, 5] to prevent extreme outlier features
    - event_count is log-scaled
    - duration is log-scaled
    """
    if not events or len(events) < 5:
        return None

    xs = np.array([e['x'] for e in events], dtype=float)
    ys = np.array([e['y'] for e in events], dtype=float)
    ts = np.array([e['t'] for e in events], dtype=float)

    # ── Velocities ──
    dt = np.diff(ts) + 1e-9
    dx = np.diff(xs)
    dy = np.diff(ys)
    distances = np.sqrt(dx**2 + dy**2)
    velocities = distances / dt

    vel_mean = float(np.mean(velocities))
    vel_std  = float(np.std(velocities)) + 1e-9

    # Clip skew/kurt to [-5, 5] — extreme values were causing features to be wild
    vel_skew = float(np.clip(stats.skew(velocities) if len(velocities) > 2 else 0.0, -5, 5))
    vel_kurt = float(np.clip(stats.kurtosis(velocities) if len(velocities) > 2 else 0.0, -5, 5))

    # ── Path efficiency ──
    total_path   = float(np.sum(distances))
    straight_dist = float(np.sqrt((xs[-1]-xs[0])**2 + (ys[-1]-ys[0])**2))
    path_efficiency = straight_dist / total_path if total_path > 0 else 1.0
    path_efficiency = float(np.clip(path_efficiency, 0.0, 1.0))

    # ── Smoothness (inverse jerk) — clipped to prevent inf ──
    if len(velocities) >= 2:
        jerk = float(np.std(np.diff(velocities) / dt[:-1])) + 1e-9
        smoothness = float(np.clip(1.0 / jerk, 0.0, 100.0))
    else:
        smoothness = 1.0

    # ── Direction change frequency ──
    angles = np.arctan2(dy, dx)
    if len(angles) >= 2:
        angle_diffs = np.abs(np.diff(angles))
        dir_changes = float(np.sum(angle_diffs > 0.5)) / len(angles)
    else:
        dir_changes = 0.0

    # ── Click precision: log-scaled so pixel distances aren't huge features ──
    click_x, click_y = xs[-1], ys[-1]
    raw_precision = float(np.sqrt((click_x - target_x)**2 + (click_y - target_y)**2))
    click_precision = float(np.log1p(raw_precision))   # log(1 + pixels)

    # ── Pause frequency (velocity < 2 px/ms, tighter threshold) ──
    pauses = float(np.sum(velocities < 2.0)) / len(velocities)

    # ── Micro-movements (<3px, tighter) ──
    micro_moves = float(np.sum(distances < 3.0)) / len(distances)

    # ── Approach speed (last 20%) ──
    idx = max(1, int(len(xs) * 0.8))
    approach_xs = xs[idx:]
    approach_ys = ys[idx:]
    if len(approach_xs) >= 2:
        approach_dists = np.sqrt(np.diff(approach_xs)**2 + np.diff(approach_ys)**2)
        approach_speed = float(np.mean(approach_dists))
    else:
        approach_speed = vel_mean

    # Log-scale count and duration to reduce variance from different movement lengths
    log_event_count = float(np.log1p(len(events)))
    log_duration    = float(np.log1p(ts[-1] - ts[0]))

    return [
        vel_mean, vel_std, vel_skew, vel_kurt,
        path_efficiency, smoothness, dir_changes,
        click_precision, pauses, micro_moves,
        approach_speed, log_event_count, log_duration
    ]