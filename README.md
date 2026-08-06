# Signal / Noise — Spam Mail Prediction

A full frontend + backend spam/ham classifier: a real trained ML model (not a
keyword demo), a futuristic web interface, and an optional feature to connect
your email inbox directly so you can classify real mail without copy-pasting.

## What's inside

```
spam_project/
  app.py                  Flask backend (API + serves the frontend)
  requirements.txt
  model/
    train_model.py        Trains the classifier (already run — model.pkl included)
    preprocess.py          Shared text-cleaning used by training + inference
    spam_data.csv          Training data (SMS Spam Collection, 5,572 labeled messages)
    model.pkl              Pretrained Naive Bayes model (ready to use)
    vectorizer.pkl         Pretrained TF-IDF vectorizer (ready to use)
  templates/
    index.html             The futuristic frontend UI
```

## Quick start

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Run the server:
   ```
   python app.py
   ```
3. Open **http://127.0.0.1:5000** in your browser.

The model is already trained (98.2% accuracy on held-out test data), so you
can run the app immediately — no training step required.

## Retraining the model (optional)

If you want to retrain from scratch or swap in your own dataset:
```
cd model
python train_model.py
```
This regenerates `model.pkl` and `vectorizer.pkl`. Keep your CSV in the same
two-column `label,message` format (`ham`/`spam`).

## Using the "Paste Message" tab

Paste any email or SMS text and click **Run Analysis**. You'll get:
- A verdict (Signal = clean, Noise = spam) with a confidence score
- The specific words/phrases that most influenced the model's decision

## Using the "Connect Inbox" tab (no copy-paste needed)

This connects to your mailbox over **IMAP** and lists your recent emails so
you can analyze them with one click — no pasting required.

**You'll need an app password**, not your normal email password, since
providers require this for third-party IMAP access when 2FA is enabled:

- **Gmail**: myaccount.google.com/apppasswords → generate a 16-character app password
- **Outlook**: account.microsoft.com/security → Advanced security options → App passwords
- **Yahoo**: Account Security → Generate app password

Steps:
1. Select your provider, enter your email and app password, click **Connect Inbox**.
2. Your 12 most recent emails load with subject/sender.
3. Click **Analyze** on any email — it's fetched, classified, and tagged inline.

**Privacy note:** your app password is only kept in your local Flask session
(a signed cookie, server-side) for the duration of your browser tab. It is
never written to disk, logged, or sent anywhere besides your own mail
provider's IMAP server. Click **Disconnect** to clear it immediately.

## Connecting your own trained model instead

If you have your own model (e.g. an LSTM, a fine-tuned transformer, or a
different classical model), replace the loading code at the top of `app.py`
and the body of `predict_message()` — just keep the same return shape:
```python
{ "label": "spam" | "clean", "confidence": 0-100, "signals": [{"label": str, "weight": str}] }
```

## Tech stack

- **Backend:** Flask, scikit-learn (TF-IDF + Multinomial Naive Bayes)
- **Email access:** Python's built-in `imaplib` / `email` (no third-party API keys needed)
- **Frontend:** vanilla HTML/CSS/JS, canvas-based oscilloscope visualization, no build step
