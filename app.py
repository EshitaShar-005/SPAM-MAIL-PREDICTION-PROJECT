"""
app.py
-------
Flask backend for the Signal/Noise spam classifier.

Endpoints:
  GET  /                        -> serves the frontend
  POST /api/predict             -> classify raw pasted text
  POST /api/inbox/connect       -> log into a mailbox over IMAP, list recent emails
  POST /api/inbox/analyze       -> fetch one email's body by uid and classify it
  POST /api/inbox/disconnect    -> clear stored session credentials

Run:
  python app.py
Then open http://127.0.0.1:5000
"""

import os
import pickle
import imaplib
import email
from email.header import decode_header

from flask import Flask, request, jsonify, render_template, session

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "model"))
from preprocess import clean_text  # noqa: E402

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

app = Flask(__name__)
# Used only to sign the local session cookie that temporarily holds IMAP
# credentials for the lifetime of the browser tab. Change this for any
# real deployment; for local single-user use the default is fine.
app.secret_key = os.environ.get("SPAM_APP_SECRET", "dev-only-local-secret-change-me")

# ---------------------------------------------------------------------------
# Load the trained model once at startup
# ---------------------------------------------------------------------------
with open(os.path.join(MODEL_DIR, "model.pkl"), "rb") as f:
    MODEL = pickle.load(f)
with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb") as f:
    VECTORIZER = pickle.load(f)

FEATURE_NAMES = VECTORIZER.get_feature_names_out()
# log P(word | spam) - log P(word | ham) for every vocab term, precomputed once
SPAM_MINUS_HAM = MODEL.feature_log_prob_[1] - MODEL.feature_log_prob_[0]

IMAP_HOSTS = {
    "gmail": "imap.gmail.com",
    "outlook": "outlook.office365.com",
    "yahoo": "imap.mail.yahoo.com",
}


# ---------------------------------------------------------------------------
# Core prediction logic
# ---------------------------------------------------------------------------
def predict_message(raw_text: str):
    cleaned = clean_text(raw_text)
    vec = VECTORIZER.transform([cleaned])
    proba = MODEL.predict_proba(vec)[0]  # [P(ham), P(spam)]
    spam_score = round(float(proba[1]) * 100, 1)
    label = "spam" if spam_score >= 50 else "clean"

    # Explainability: which words in THIS message pushed it toward spam
    tokens = set(cleaned.split())
    vocab_index = {t: i for i, t in enumerate(FEATURE_NAMES)}
    contributions = []
    for tok in tokens:
        if tok in vocab_index:
            idx = vocab_index[tok]
            contributions.append((tok, SPAM_MINUS_HAM[idx]))
    contributions.sort(key=lambda x: x[1], reverse=True)
    top_signals = [
        {"label": word, "weight": f"{'+' if score >= 0 else ''}{round(score, 2)}"}
        for word, score in contributions[:6]
        if score > 0
    ]

    return {
        "label": label,
        "confidence": spam_score,
        "signals": top_signals,
    }


# ---------------------------------------------------------------------------
# IMAP helpers
# ---------------------------------------------------------------------------
def decode_mime(value):
    if not value:
        return ""
    parts = decode_header(value)
    out = []
    for text, enc in parts:
        if isinstance(text, bytes):
            out.append(text.decode(enc or "utf-8", errors="ignore"))
        else:
            out.append(text)
    return "".join(out)


def get_email_body(msg):
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp:
                charset = part.get_content_charset() or "utf-8"
                return part.get_payload(decode=True).decode(charset, errors="ignore")
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                charset = part.get_content_charset() or "utf-8"
                return part.get_payload(decode=True).decode(charset, errors="ignore")
        return ""
    else:
        charset = msg.get_content_charset() or "utf-8"
        return msg.get_payload(decode=True).decode(charset, errors="ignore")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True)
    text = (data.get("message") or "").strip()
    if not text:
        return jsonify({"error": "empty message"}), 400
    return jsonify(predict_message(text))


@app.route("/api/inbox/connect", methods=["POST"])
def api_inbox_connect():
    data = request.get_json(force=True)
    provider = data.get("provider", "gmail")
    address = (data.get("email") or "").strip()
    app_password = data.get("app_password") or ""
    limit = int(data.get("limit", 12))

    host = IMAP_HOSTS.get(provider, provider)  # allow custom host string too

    try:
        imap = imaplib.IMAP4_SSL(host)
        imap.login(address, app_password)
        imap.select("INBOX", readonly=True)

        status, uids = imap.search(None, "ALL")
        if status != "OK":
            return jsonify({"error": "could not read inbox"}), 400

        uid_list = uids[0].split()[-limit:]
        uid_list.reverse()  # newest first

        messages = []
        for uid in uid_list:
            status, msg_data = imap.fetch(uid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
            if status != "OK":
                continue
            raw_header = msg_data[0][1]
            msg = email.message_from_bytes(raw_header)
            messages.append({
                "uid": uid.decode(),
                "from": decode_mime(msg.get("From")),
                "subject": decode_mime(msg.get("Subject")) or "(no subject)",
                "date": msg.get("Date", ""),
            })

        imap.logout()

        # Keep credentials server-side only, for this browser session,
        # so the user doesn't need to re-enter them to analyze an email.
        session["imap_host"] = host
        session["imap_email"] = address
        session["imap_password"] = app_password

        return jsonify({"messages": messages})

    except imaplib.IMAP4.error as e:
        return jsonify({"error": f"login failed: {str(e)}"}), 401
    except Exception as e:
        return jsonify({"error": f"connection failed: {str(e)}"}), 500


@app.route("/api/inbox/analyze", methods=["POST"])
def api_inbox_analyze():
    data = request.get_json(force=True)
    uid = data.get("uid")
    if not uid:
        return jsonify({"error": "missing uid"}), 400

    host = session.get("imap_host")
    address = session.get("imap_email")
    app_password = session.get("imap_password")
    if not host or not address:
        return jsonify({"error": "not connected — connect your inbox first"}), 401

    try:
        imap = imaplib.IMAP4_SSL(host)
        imap.login(address, app_password)
        imap.select("INBOX", readonly=True)

        status, msg_data = imap.fetch(uid.encode(), "(RFC822)")
        if status != "OK":
            return jsonify({"error": "could not fetch message"}), 400

        raw_email = msg_data[0][1]
        msg = email.message_from_bytes(raw_email)
        body = get_email_body(msg)
        subject = decode_mime(msg.get("Subject"))
        sender = decode_mime(msg.get("From"))

        imap.logout()

        result = predict_message(f"{subject}\n{body}")
        result["subject"] = subject
        result["from"] = sender
        result["preview"] = body.strip()[:400]
        return jsonify(result)

    except imaplib.IMAP4.error as e:
        return jsonify({"error": f"IMAP error: {str(e)}"}), 401
    except Exception as e:
        return jsonify({"error": f"analysis failed: {str(e)}"}), 500


@app.route("/api/inbox/disconnect", methods=["POST"])
def api_inbox_disconnect():
    session.pop("imap_host", None)
    session.pop("imap_email", None)
    session.pop("imap_password", None)
    return jsonify({"ok": True})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
