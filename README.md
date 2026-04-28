# SENTINELX — Behavioral Biometric Authentication

## Setup & Run

```bash
# Install dependencies
pip install -r requirements.txt

# Start the server
python app.py
```

Then open http://localhost:5000 in your browser.

## Usage Flow

1. **Screen 1 — Login/Signup** (`/`)
   - Create an account or log in

2. **Screen 2 — Train & Capture Data** (`/train`)
   - Phase 1: Type 15 sentences to capture keyboard biometrics
   - Phase 2: Click 40 mouse targets to capture mouse biometrics
   - Models train automatically after completion

3. **Screen 3 — Live Testing** (`/live`)
   - Type freely in the text area
   - Click the pulsing mouse targets
   - Watch real-time trust scores update as your behavior is verified

## File Structure

```
sentinelx/
├── app.py                  # Flask routes + DB
├── feature_extraction.py   # Keystroke + mouse feature extractors
├── model_trainer.py        # Train Isolation Forest + One-Class SVM
├── predictor.py            # Real-time trust score prediction
├── training_ui_prompts.py  # Sentences + target coordinates
├── models/                 # Saved .pkl models (auto-created)
├── templates/
│   ├── base.html, auth.html, train.html, live.html
└── static/css/style.css
```
