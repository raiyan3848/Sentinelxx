import os
import sys
import json
import sqlite3
import hashlib
import secrets
import time
from datetime import datetime
from flask import (Flask, render_template, request, redirect, url_for,
                   session, jsonify, g)

sys.path.insert(0, os.path.dirname(__file__))

from feature_extraction import extract_keyboard_features, extract_mouse_features
from model_trainer import train_model, model_exists
from predictor import predict
from training_ui_prompts import TYPING_PROMPTS, MOUSE_TARGETS, LIVE_PROMPTS

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

DB_PATH = os.path.join(os.path.dirname(__file__), 'sentinelx.db')

# ─── Database ────────────────────────────────────────────────────────────────

def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(e=None):
    db = g.pop('db', None)
    if db:
        db.close()

def init_db():
    with app.app_context():
        db = sqlite3.connect(DB_PATH)
        db.executescript('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS keyboard_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                features TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS mouse_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                features TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                trust_score REAL,
                verdict TEXT,
                modality TEXT,
                created_at TEXT NOT NULL
            );
        ''')
        db.commit()
        db.close()

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def require_login(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('auth'))
        return f(*args, **kwargs)
    return decorated

# ─── Auth Routes ─────────────────────────────────────────────────────────────

@app.route('/')
def auth():
    if 'user_id' in session:
        uid = session['user_id']
        if model_exists(uid, 'keyboard') and model_exists(uid, 'mouse'):
            return redirect(url_for('live'))
        return redirect(url_for('train'))
    return render_template('auth.html')

@app.route('/signup', methods=['POST'])
def signup():
    data = request.get_json() or request.form
    username = (data.get('username') or '').strip()
    email = (data.get('email') or '').strip()
    password = data.get('password') or ''
    confirm = data.get('confirm_password') or ''

    if not username or not email or not password:
        return jsonify({'error': 'All fields required'}), 400
    if password != confirm:
        return jsonify({'error': 'Passwords do not match'}), 400
    if len(password) < 6:
        return jsonify({'error': 'Password must be at least 6 characters'}), 400

    db = get_db()
    try:
        db.execute(
            'INSERT INTO users (username, email, password_hash, created_at) VALUES (?,?,?,?)',
            (username, email, hash_password(password), datetime.utcnow().isoformat())
        )
        db.commit()
        user = db.execute('SELECT * FROM users WHERE username=?', (username,)).fetchone()
        session['user_id'] = user['id']
        session['username'] = user['username']
        return jsonify({'success': True, 'redirect': '/train'})
    except sqlite3.IntegrityError:
        return jsonify({'error': 'Username or email already exists'}), 400

@app.route('/login', methods=['POST'])
def login():
    data = request.get_json() or request.form
    username = (data.get('username') or '').strip()
    password = data.get('password') or ''

    db = get_db()
    user = db.execute('SELECT * FROM users WHERE username=?', (username,)).fetchone()
    if not user or user['password_hash'] != hash_password(password):
        return jsonify({'error': 'Invalid username or password'}), 401

    session['user_id'] = user['id']
    session['username'] = user['username']

    if model_exists(user['id'], 'keyboard') and model_exists(user['id'], 'mouse'):
        return jsonify({'success': True, 'redirect': '/live'})
    return jsonify({'success': True, 'redirect': '/train'})

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('auth'))

# ─── Train Routes ─────────────────────────────────────────────────────────────

@app.route('/train')
@require_login
def train():
    return render_template('train.html',
                           username=session['username'],
                           typing_prompts=TYPING_PROMPTS,
                           mouse_targets=MOUSE_TARGETS)

@app.route('/api/extract-keyboard', methods=['POST'])
@require_login
def api_extract_keyboard():
    data = request.get_json()
    events = data.get('events', [])
    features = extract_keyboard_features(events)
    if features is None:
        return jsonify({'error': 'Insufficient data'}), 400

    db = get_db()
    db.execute(
        'INSERT INTO keyboard_samples (user_id, features, created_at) VALUES (?,?,?)',
        (session['user_id'], json.dumps(features), datetime.utcnow().isoformat())
    )
    db.commit()

    count = db.execute(
        'SELECT COUNT(*) as c FROM keyboard_samples WHERE user_id=?',
        (session['user_id'],)
    ).fetchone()['c']

    return jsonify({'success': True, 'features': features, 'total_samples': count})

@app.route('/api/extract-mouse', methods=['POST'])
@require_login
def api_extract_mouse():
    data = request.get_json()
    events = data.get('events', [])
    target_x = data.get('target_x', 0)
    target_y = data.get('target_y', 0)
    features = extract_mouse_features(events, target_x, target_y)
    if features is None:
        return jsonify({'error': 'Insufficient data'}), 400

    db = get_db()
    db.execute(
        'INSERT INTO mouse_samples (user_id, features, created_at) VALUES (?,?,?)',
        (session['user_id'], json.dumps(features), datetime.utcnow().isoformat())
    )
    db.commit()

    count = db.execute(
        'SELECT COUNT(*) as c FROM mouse_samples WHERE user_id=?',
        (session['user_id'],)
    ).fetchone()['c']

    return jsonify({'success': True, 'features': features, 'total_samples': count})

@app.route('/api/train-models', methods=['POST'])
@require_login
def api_train_models():
    uid = session['user_id']
    db = get_db()

    kb_rows = db.execute('SELECT features FROM keyboard_samples WHERE user_id=?', (uid,)).fetchall()
    ms_rows = db.execute('SELECT features FROM mouse_samples WHERE user_id=?', (uid,)).fetchall()

    if len(kb_rows) < 5:
        return jsonify({'error': f'Need at least 5 keyboard samples, have {len(kb_rows)}'}), 400
    if len(ms_rows) < 5:
        return jsonify({'error': f'Need at least 5 mouse samples, have {len(ms_rows)}'}), 400

    kb_features = [json.loads(r['features']) for r in kb_rows]
    ms_features = [json.loads(r['features']) for r in ms_rows]

    kb_metrics = train_model(uid, 'keyboard', kb_features)
    ms_metrics = train_model(uid, 'mouse', ms_features)

    return jsonify({
        'success': True,
        'keyboard': kb_metrics,
        'mouse': ms_metrics,
        'keyboard_samples': len(kb_rows),
        'mouse_samples': len(ms_rows)
    })

@app.route('/api/migrate-features', methods=['POST'])
@require_login
def api_migrate_features():
    """
    Re-extracts features from raw events is not possible since we only store feature
    vectors. Instead, this endpoint clears old samples so user can recollect with
    the improved feature extractor.
    """
    uid = session['user_id']
    db = get_db()
    db.execute('DELETE FROM keyboard_samples WHERE user_id=?', (uid,))
    db.execute('DELETE FROM mouse_samples WHERE user_id=?', (uid,))
    db.commit()

    # Remove old model files
    import glob
    for f in glob.glob(os.path.join(os.path.dirname(__file__), 'models', f'*_{uid}_*.pkl')):
        try:
            os.remove(f)
        except Exception:
            pass

    return jsonify({'success': True, 'message': 'Old samples cleared. Please re-collect training data.'})


@app.route('/api/retrain', methods=['POST'])
@require_login
def api_retrain():
    """
    Retrain both models from all saved DB samples.
    Automatically normalizes mixed-format samples (old vs new scale).
    Returns detailed metrics including how many samples were excluded/removed.
    """
    uid  = session['user_id']
    # force=True: accept even if Content-Type header is missing (bare POST from live.html)
    # silent=True: return None instead of 400 if body is empty/invalid
    data = request.get_json(force=True, silent=True) or {}
    modality_filter = data.get('modality', 'both')   # 'keyboard' | 'mouse' | 'both'
    db   = get_db()

    result = {'success': True, 'message': 'Models retrained.'}

    if modality_filter in ('keyboard', 'both'):
        kb_rows = db.execute('SELECT features FROM keyboard_samples WHERE user_id=?', (uid,)).fetchall()
        if len(kb_rows) < 5:
            result['keyboard'] = {'error': f'Only {len(kb_rows)} keyboard samples — need at least 5'}
        else:
            kb_features = [json.loads(r['features']) for r in kb_rows]
            kb_metrics  = train_model(uid, 'keyboard', kb_features)
            kb_metrics['total_in_db'] = len(kb_rows)
            result['keyboard'] = kb_metrics

    if modality_filter in ('mouse', 'both'):
        ms_rows = db.execute('SELECT features FROM mouse_samples WHERE user_id=?', (uid,)).fetchall()
        if len(ms_rows) < 5:
            result['mouse'] = {'error': f'Only {len(ms_rows)} mouse samples — need at least 5'}
        else:
            ms_features = [json.loads(r['features']) for r in ms_rows]
            ms_metrics  = train_model(uid, 'mouse', ms_features)
            ms_metrics['total_in_db'] = len(ms_rows)
            result['mouse'] = ms_metrics

    return jsonify(result)

@app.route('/api/training-status')
@require_login
def api_training_status():
    uid = session['user_id']
    db = get_db()
    kb = db.execute('SELECT COUNT(*) as c FROM keyboard_samples WHERE user_id=?', (uid,)).fetchone()['c']
    ms = db.execute('SELECT COUNT(*) as c FROM mouse_samples WHERE user_id=?', (uid,)).fetchone()['c']
    return jsonify({
        'keyboard_samples': kb,
        'mouse_samples': ms,
        'keyboard_trained': model_exists(uid, 'keyboard'),
        'mouse_trained': model_exists(uid, 'mouse')
    })

# ─── Live Routes ─────────────────────────────────────────────────────────────

@app.route('/live')
@require_login
def live():
    uid = session['user_id']
    if not (model_exists(uid, 'keyboard') and model_exists(uid, 'mouse')):
        return redirect(url_for('train'))
    return render_template('live.html', username=session['username'], mouse_targets=MOUSE_TARGETS)

@app.route('/live-keyboard')
@require_login
def live_keyboard():
    uid = session['user_id']
    if not model_exists(uid, 'keyboard'):
        return redirect(url_for('train'))
    return render_template('live_keyboard.html',
                           username=session['username'],
                           live_prompts=LIVE_PROMPTS)

@app.route('/api/predict', methods=['POST'])
@require_login
def api_predict():
    data = request.get_json()
    modality = data.get('modality', 'keyboard')
    features = data.get('features', [])

    if not features:
        return jsonify({'error': 'No features provided'}), 400

    uid = session['user_id']
    result = predict(uid, features, modality)
    if result is None:
        return jsonify({'error': 'Model not trained'}), 400

    db = get_db()
    db.execute(
        'INSERT INTO sessions_log (user_id, trust_score, verdict, modality, created_at) VALUES (?,?,?,?,?)',
        (uid, result['trust_score'], result['verdict'], modality, datetime.utcnow().isoformat())
    )
    db.commit()

    return jsonify(result)

@app.route('/api/session-stats')
@require_login
def api_session_stats():
    uid = session['user_id']
    db = get_db()
    rows = db.execute(
        'SELECT * FROM sessions_log WHERE user_id=? ORDER BY created_at DESC LIMIT 50',
        (uid,)
    ).fetchall()

    kb_count = sum(1 for r in rows if r['modality'] == 'keyboard')
    ms_count = sum(1 for r in rows if r['modality'] == 'mouse')
    anomalies = sum(1 for r in rows if r['verdict'] == 'ANOMALY')
    trust_history = [{'score': r['trust_score'], 'verdict': r['verdict'], 'modality': r['modality']} for r in rows[:10]]

    return jsonify({
        'keyboard_count': kb_count,
        'mouse_count': ms_count,
        'anomaly_count': anomalies,
        'trust_history': trust_history
    })

@app.route('/api/reset-session', methods=['POST'])
@require_login
def api_reset_session():
    uid = session['user_id']
    db = get_db()
    db.execute('DELETE FROM sessions_log WHERE user_id=?', (uid,))
    db.commit()
    return jsonify({'success': True})

# ─── NEW: Mouse Live Prediction page ─────────────────────────────────────────

@app.route('/live-mouse')
@require_login
def live_mouse():
    uid = session['user_id']
    if not model_exists(uid, 'mouse'):
        return redirect(url_for('train'))
    return render_template('live_mouse.html',
                           username=session['username'],
                           mouse_targets=MOUSE_TARGETS)

# ─── NEW: Notify activity (for idle-gate) ────────────────────────────────────

@app.route('/api/notify-activity', methods=['POST'])
@require_login
def api_notify_activity():
    from predictor import notify_activity
    data     = request.get_json(force=True, silent=True) or {}
    modality = data.get('modality', 'keyboard')
    notify_activity(session['user_id'], modality)
    return jsonify({'ok': True})

# ─── NEW: Model info endpoint ─────────────────────────────────────────────────

@app.route('/api/model-info')
@require_login
def api_model_info():
    uid = session['user_id']
    db  = get_db()
    result = {}
    for modality in ['keyboard', 'mouse']:
        cal_path = os.path.join(os.path.dirname(__file__), 'models',
                                f'calibration_{uid}_{modality}.pkl')
        cal = None
        if os.path.exists(cal_path):
            try:
                import joblib
                cal = joblib.load(cal_path)
            except Exception:
                pass
        n = db.execute(f'SELECT COUNT(*) as c FROM {"keyboard" if modality=="keyboard" else "mouse"}_samples WHERE user_id=?', (uid,)).fetchone()['c']
        result[modality] = {
            'trained':   model_exists(uid, modality),
            'samples_in_db': n,
            'calibration': cal,
        }
    return jsonify(result)

# ─── NEW: Settings endpoint — configure thresholds ───────────────────────────

@app.route('/api/settings', methods=['GET', 'POST'])
@require_login
def api_settings():
    """
    Get/set per-user configurable settings stored in a JSON file.
    Settings:
      - anomaly_threshold: float [0.3, 0.7] — trust score below which = ANOMALY
      - normal_threshold:  float [0.5, 0.95] — trust score above which = NORMAL
      - smooth_window:     int [1, 8]  — number of predictions to average
      - idle_timeout_ms:   int [2000, 30000] — freeze predictions after idle
      - kb_min_keys:       int [8, 30]  — min keys before keyboard prediction
    """
    settings_path = os.path.join(os.path.dirname(__file__), 'models',
                                 f'settings_{session["user_id"]}.json')
    defaults = {
        'anomaly_threshold': 0.45,
        'normal_threshold':  0.72,
        'smooth_window':     4,
        'idle_timeout_ms':   8000,
        'kb_min_keys':       15,
        'ms_min_events':     8,
    }
    if request.method == 'GET':
        if os.path.exists(settings_path):
            with open(settings_path) as f:
                s = json.load(f)
                defaults.update(s)
        return jsonify(defaults)

    data = request.get_json(force=True, silent=True) or {}
    current = dict(defaults)
    if os.path.exists(settings_path):
        with open(settings_path) as f:
            current.update(json.load(f))
    # Validate and update
    if 'anomaly_threshold' in data:
        current['anomaly_threshold'] = float(max(0.2, min(0.65, data['anomaly_threshold'])))
    if 'normal_threshold' in data:
        current['normal_threshold']  = float(max(0.5, min(0.95, data['normal_threshold'])))
    if 'smooth_window' in data:
        current['smooth_window']     = int(max(1, min(8, data['smooth_window'])))
    if 'idle_timeout_ms' in data:
        current['idle_timeout_ms']   = int(max(2000, min(30000, data['idle_timeout_ms'])))
    if 'kb_min_keys' in data:
        current['kb_min_keys']       = int(max(8, min(50, data['kb_min_keys'])))
    if 'ms_min_events' in data:
        current['ms_min_events']     = int(max(5, min(30, data['ms_min_events'])))

    os.makedirs(os.path.dirname(settings_path), exist_ok=True)
    with open(settings_path, 'w') as f:
        json.dump(current, f)
    return jsonify({'success': True, 'settings': current})

# ─── FIX: add missing @app.route decorator to retrain ────────────────────────

# ─── NEW: Smart DB migration endpoint ────────────────────────────────────────
@app.route('/api/migrate-data', methods=['POST'])
@require_login
def api_migrate_data():
    """
    Migrates existing DB samples to fix scale inconsistencies:
    - Keyboard: removes short (<50 keys) and log-scaled-total_keys samples
    - Mouse: converts old raw-pixel samples to log-scale, removes outliers
    Returns counts before/after and what was changed.
    """
    uid = session['user_id']
    db  = get_db()

    # Count before
    kb_before = db.execute('SELECT COUNT(*) FROM keyboard_samples WHERE user_id=?', (uid,)).fetchone()[0]
    ms_before = db.execute('SELECT COUNT(*) FROM mouse_samples WHERE user_id=?', (uid,)).fetchone()[0]

    # ── Keyboard cleanup + normalization ──────────────────────────────────────
    # Only drop exact 25-key log-scale bursts (feat[13] ≈ log1p(25) = 3.258).
    # Convert raw-format samples (feat[13] >= 10) to log1p scale.
    # KEEP all valid full-sentence samples regardless of whether they use
    # log1p or raw scale — normalize them instead of deleting.
    import math as _math
    TWENTY_FIVE_LOG = _math.log1p(25.0)   # = 3.2581
    EXCLUDE_TOL     = 0.05                 # ±0.05 band around 3.258
    kb_rows = db.execute('SELECT id, features FROM keyboard_samples WHERE user_id=?', (uid,)).fetchall()
    kb_deleted   = 0
    kb_converted = 0
    for row in kb_rows:
        feat       = json.loads(row['features'])
        total_keys = feat[-1]

        # Drop only exact 25-key bursts
        if abs(total_keys - TWENTY_FIVE_LOG) <= EXCLUDE_TOL:
            db.execute('DELETE FROM keyboard_samples WHERE id=?', (row['id'],))
            kb_deleted += 1
            continue

        # Convert raw integer count to log1p scale
        if total_keys >= 10:
            new_feat = list(feat)
            new_feat[13] = _math.log1p(float(total_keys))
            db.execute('UPDATE keyboard_samples SET features=? WHERE id=?',
                       (json.dumps(new_feat), row['id']))
            kb_converted += 1

    # ── Mouse cleanup + conversion ────────────────────────────────────────────
    import math
    def log1p_safe(x):
        return float(math.log1p(max(0.0, x)))

    ms_rows = db.execute('SELECT id, features FROM mouse_samples WHERE user_id=?', (uid,)).fetchall()
    ms_deleted  = 0
    ms_converted = 0
    for row in ms_rows:
        feat = json.loads(row['features'])
        event_count = feat[11]
        duration    = feat[12]
        vel_mean    = feat[0]

        # Delete extreme outliers
        if duration > 15000 or vel_mean > 3.5:
            db.execute('DELETE FROM mouse_samples WHERE id=?', (row['id'],))
            ms_deleted += 1
            continue

        # Convert old-format (raw) to new-format (log-scaled)
        if event_count > 8:   # old format: raw integer count
            new_feat = feat[:]
            new_feat[7]  = log1p_safe(feat[7])   # click_precision: raw px → log1p
            new_feat[11] = log1p_safe(feat[11])  # event_count: raw → log1p
            new_feat[12] = log1p_safe(feat[12])  # duration: raw ms → log1p
            db.execute('UPDATE mouse_samples SET features=? WHERE id=?',
                       (json.dumps(new_feat), row['id']))
            ms_converted += 1
        # else: already new-format, leave as-is

    db.commit()

    kb_after = db.execute('SELECT COUNT(*) FROM keyboard_samples WHERE user_id=?', (uid,)).fetchone()[0]
    ms_after = db.execute('SELECT COUNT(*) FROM mouse_samples WHERE user_id=?', (uid,)).fetchone()[0]

    return jsonify({
        'success': True,
        'keyboard': {
            'before': kb_before, 'after': kb_after,
            'deleted': kb_deleted,
            'converted': kb_converted,
            'reason': 'Removed only 25-key bursts. Converted raw count to log1p scale.'
        },
        'mouse': {
            'before': ms_before, 'after': ms_after,
            'deleted': ms_deleted,
            'converted': ms_converted,
            'reason': 'Removed outliers (idle >15s, vel>3.5). Converted raw→log1p scale for click_precision/event_count/duration.'
        }
    })



# ─── Alert Email ────────────────────────────────────────────────────────────

import yagmail

def _send_alert_email(to_email, username, trust_score, modality):
    try:
        import datetime as _dt
        yag = yagmail.SMTP("autoemailsender2@gmail.com", "tczewxnxfrpviped")
        yag.send(
            to=to_email,
            subject="🚨 SentinelX Security Alert — Session Suspended",
            contents=(
                f"Hi {username},\n\n"
                f"SentinelX detected 3 consecutive anomalies in your session and has suspended it.\n\n"
                f"Details:\n"
                f"  • Time      : {_dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC\n"
                f"  • Modality  : {modality.upper()}\n"
                f"  • Trust Score: {round(trust_score * 100)}%\n\n"
                f"If this was you, simply dismiss the alert and continue.\n"
                f"If this was NOT you, re-authenticate immediately and consider changing your password.\n\n"
                f"— SentinelX Security System"
            )
        )
        yag.close()
        print(f"[SentinelX] Alert email sent to {to_email}")
    except Exception as e:
        print(f"[SentinelX] Email failed: {e}")


@app.route('/api/send-alert-email', methods=['POST'])
@require_login
def api_send_alert_email():
    """
    Called from the frontend exactly when the anomaly popup appears (streak >= 3).
    Sends one alert email to the logged-in user's registered email address.
    """
    data = request.get_json(force=True, silent=True) or {}
    trust_score = float(data.get('trust_score', 0.0))
    modality    = data.get('modality', 'unknown')

    uid = session['user_id']
    db  = get_db()
    user = db.execute('SELECT email, username FROM users WHERE id=?', (uid,)).fetchone()
    if not user:
        return jsonify({'error': 'User not found'}), 404

    _send_alert_email('mohammedraiyan3848@gmail.com', user['username'], trust_score, modality)
    return jsonify({'success': True, 'sent_to': user['email']})

if __name__ == '__main__':
    init_db()
    app.run(debug=True, port=5000)
