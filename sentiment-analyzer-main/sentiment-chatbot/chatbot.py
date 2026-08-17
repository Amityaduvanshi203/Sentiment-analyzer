import os
import io
import base64
from flask import Flask, request, jsonify, session, render_template, redirect, url_for, Response
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
# from transformers import pipeline # Removed top-level import
from wordcloud import WordCloud
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()
# from fpdf import FPDF # Deprecated
# from weasyprint import HTML # Requires GTK
from xhtml2pdf import pisa
import csv
from datetime import datetime
import csv

app = Flask(__name__)
app.secret_key = 'supersecretkey'
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ---------- NLTK resources ----------
for pkg, path in [
    ('vader_lexicon', 'sentiment/vader_lexicon'),
    ('stopwords', 'corpora/stopwords'),
    ('punkt', 'tokenizers/punkt'),
    ('punkt_tab', 'tokenizers/punkt_tab')
]:
    try:
        nltk.data.find(path)
    except LookupError:
        nltk.download(pkg)

# ---------- dummy users ----------
users = {"admin": "password123", "user1": "pass1"}

# ---------- sentiment objects ----------
stop_words = set(stopwords.words('english'))
sia = SentimentIntensityAnalyzer()

# Lazy loading wrapper for the pipeline
# Load pipeline at startup to avoid first-request timeout
print("Loading ML model...")
try:
    from transformers import pipeline
    _classifier_pipeline = pipeline(
        task='sentiment-analysis',
        model="distilbert-base-uncased-finetuned-sst-2-english"
    )
    print("ML model loaded successfully.")
except Exception as e:
    print(f"WARNING: Could not load ML model: {e}")
    _classifier_pipeline = None

def get_sentiment_pipeline():
    return _classifier_pipeline

# ---------- helper functions ----------
def remove_stopwords(text: str) -> str:
    tokens = word_tokenize(text)
    # [FIX] Keep 'not' and 'no' to preserve negation context for partial processing if needed
    # But strictly for wordclouds, we might want to remove them. 
    # For now, let's keep the standard list but apply analysis on raw text.
    return ' '.join([w for w in tokens if w.lower() not in stop_words])

def sentiment_details(raw_comment: str):
    # [FIX 1] Analyze the RAW comment to preserve "not", "never", etc.
    # This fixes the Negation Bug.
    score = sia.polarity_scores(raw_comment)['compound']
    abs_score = abs(score)
    
    # ML Analysis on full context
    classifier = get_sentiment_pipeline()
    if classifier:
        try:
            ml_result = classifier(raw_comment)[0]
            ml_label = ml_result['label']
            ml_conf = ml_result['score'] # Confidence score (0-1)
        except Exception:
            ml_label = "NEUTRAL"
            ml_conf = 0
    else:
        # Fallback if ML model isn't loaded
        ml_label = "NEUTRAL"
        ml_conf = 0

    print(f"DEBUG: Text='{raw_comment}' | Vader={score} | ML={ml_label} ({ml_conf})")

    # [FIX 2] Hybrid Logic for Sarcasm & Conflict Resolution
    # Base assumption: ML model (DistilBERT) is better at context/sarcasm
    
    final_label = "NEUTRAL"
    final_score = 0
    
    # Case A: Strong Agreement (e.g. Both say Positive)
    if (score > 0 and ml_label == "POSITIVE") or (score < 0 and ml_label == "NEGATIVE"):
        final_label = ml_label
        final_score = abs_score if ml_label == "POSITIVE" else -abs_score
        
    # Case B: Conflict (Sarcasm or Negation mismatch)
    else:
        # Trust ML if confidence is high, otherwise fall back to VADER
        if ml_conf > 0.75:
            final_label = ml_label
            # If VADER was wrong, we simulate a score based on ML confidence
            final_score = ml_conf if ml_label == "POSITIVE" else -ml_conf
        else:
            # Low confidence? Trust VADER's intensity
            if score > 0.05: final_label = "POSITIVE"; final_score = score
            elif score < -0.05: final_label = "NEGATIVE"; final_score = score
            else: final_label = "NEUTRAL"; final_score = 0

    # [FIX 3] Contextual Overrides (The "Dictionary of Bad Things")
    # This helps catch specific domain sarcasms like "loading screen forever"
    negative_patterns = [
        "loading screen", "forever", "taking its time", "crash", "bug", 
        "broken", "waste", "worst", "slow"
    ]
    
    # If the comment is currently marked POSITIVE but contains a known negative pattern
    if final_label == "POSITIVE":
        lower_raw = raw_comment.lower()
        for pat in negative_patterns:
            # [Refining Prevention] Don't trigger if it's actually a "No X" statement (simple heuristic)
            if pat in ["bug", "crash", "broken"] and f"no {pat}" in lower_raw:
                continue
                
            if pat in lower_raw:
                print(f"DEBUG: Override triggered by pattern '{pat}'")
                final_label = "NEGATIVE"
                final_score = -0.5 # Default negative penalty
                break

    # [FIX 4] Litotes / Double Negation Overrides (The "Not bad" fix)
    # These phrases are explicitly POSITIVE despite containing negative words.
    litotes_patterns = [
        "not the worst", "not bad", "not terrible", "not slow", "not disappointing"
    ]
    lower_raw = raw_comment.lower()
    for pat in litotes_patterns:
        if pat in lower_raw:
            print(f"DEBUG: Litotes Override triggered by pattern '{pat}'")
            final_label = "POSITIVE"
            final_score = 0.5 
            break

    # Extract keywords for Wordclouds (using stripped text)
    processed = remove_stopwords(raw_comment)
    words = processed.split()
    pos_words, neg_words = [], []
    
    # Keyword attribution based on VADER individual word scores
    for w in words:
        w_score = sia.polarity_scores(w)['compound']
        if w_score > 0.05: pos_words.append(w)
        elif w_score < -0.05: neg_words.append(w)

    # Sanity check: If label is POSITIVE but no pos_words, the sentence itself is the "positive" unit
    # (Optional: this prevents empty word lists for things like "I am happy")
    
    return pos_words, neg_words, final_score, final_label

    return pos_words, neg_words, final_score, final_label

def identify_theme(text: str) -> str:
    text = text.lower()
    themes = {
        "Performance": ["slow", "lag", "crash", "freeze", "load", "perform", "fast", "speed"],
        "Usability": ["ui", "ux", "design", "color", "button", "screen", "navigat", "user", "friendly"],
        "Stability/Bugs": ["bug", "error", "broken", "fail", "glitch", "work"],
        "Accessibility": ["font", "size", "read", "colorblind", "contrast", "audio"],
        "Policy/Legal": ["term", "condition", "privacy", "data", "gdpr", "legal", "policy"]
    }
    for theme, keywords in themes.items():
        if any(k in text for k in keywords):
            return theme
    return "General"

def extract_text_from_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == '.pdf':
        import PyPDF2
        text = ''
        with open(path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for p in reader.pages:
                t = p.extract_text()
                if t:
                    text += t + '\n'
        return text
    if ext == '.docx':
        import docx
        doc = docx.Document(path)
        return "\n".join([p.text for p in doc.paragraphs])
    if ext in ['.xlsx', '.xls']:
        df = pd.read_excel(path, dtype=str).fillna('')
        return "\n".join([" ".join(row) for row in df.values])
    if ext == '.txt':
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()
    raise ValueError("Unsupported file type")


def split_comments(text: str) -> list[str]:
    """Break raw text into sentence-level comments for better sentiment counting."""
    sentences = []
    for sentence in sent_tokenize(text):
        s = sentence.strip()
        if s:
            sentences.append(s)
    return sentences


def make_wordcloud_base64(text: str) -> str:
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

def make_sentiment_barchart(counts: dict) -> str:
    # counts = {'POSITIVE': x, 'NEGATIVE': y, 'NEUTRAL': z}
    labels = list(counts.keys())
    values = list(counts.values())
    
    # Dynamic colors
    colors = ['#22c55e', '#ef4444', '#94a3b8'] # green, red, gray
    # Map labels to colors ensuring correct order if dict is unordered
    color_map = {'POSITIVE': '#22c55e', 'NEGATIVE': '#ef4444', 'NEUTRAL': '#94a3b8'}
    plot_colors = [color_map.get(l, '#94a3b8') for l in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=plot_colors, alpha=0.8)
    
    ax.set_title('Sentiment Distribution', fontsize=12)
    ax.set_ylabel('Count')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Add counts on top of bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.getvalue()).decode()

import uuid

# Global cache for analysis results (Simple in-memory storage)
# In production, use Redis or a database.
ANALYSIS_CACHE = {}

# ---------- routes ----------
@app.route('/')
def home():
    if session.get("logged_in"):
        return redirect(url_for('analysis_page'))
    return render_template("login.html")

@app.route('/analysis')
def analysis_page():
    if not session.get("logged_in"):
        return redirect(url_for('home'))
    return render_template("analysis.html")

# ---------- API endpoints ----------
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    admin_id = data.get("adminId")
    password = data.get("password")
    if users.get(admin_id) == password:
        session['logged_in'] = True
        return jsonify({"success": True})
    return jsonify({"success": False, "error": "Invalid Admin ID or Password"}), 401

@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({"success": True})

@app.route('/analyze', methods=['POST'])
def analyze():
    if not session.get("logged_in"):
        return jsonify({"error": "Unauthorized"}), 401

    comment_text = request.form.get('comment', '').strip()
    file = request.files.get('file')
    all_comments = []
    if comment_text:
        all_comments.append(comment_text)
    if file and file.filename:
        path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(path)
        try:
            text = extract_text_from_file(path)
            for sentence in split_comments(text):
                all_comments.append(sentence)
        finally:
            if os.path.exists(path):
                os.remove(path)

    if comment_text:
        for sentence in split_comments(comment_text):
            all_comments.append(sentence)

    if not all_comments:
        return jsonify({"error": "No comment or file provided."}), 400

    pos_words, neg_words = [], []
    pos_values, neg_values = [], []
    # --- Phase 2: Themes & Manual Review Sorting ---
    theme_counts = {}
    sentiment_counts = {'POSITIVE': 0, 'NEGATIVE': 0, 'NEUTRAL': 0}
    detailed_results = [] # List of dicts for export/review

    for c in all_comments:
        pw, nw, sc, lab = sentiment_details(c)
        
        # Accumulate words/scores (merged from previous loop)
        pos_words += pw
        neg_words += nw
        if lab == "NEGATIVE": neg_values.append(abs(sc))
        elif lab == "POSITIVE": pos_values.append(abs(sc))
        
        # Counts
        sentiment_counts[lab] = sentiment_counts.get(lab, 0) + 1
        
        # Themes
        theme = identify_theme(c)
        theme_counts[theme] = theme_counts.get(theme, 0) + 1
        
        detailed_results.append({
            "text": c,
            "label": lab,
            "score": sc,
            "theme": theme,
            "confidence": abs(sc) 
        })
    
    # Calculate Averages (merged logic)
    avg_pos = sum(pos_values) / len(pos_values) if pos_values else 0
    avg_neg = sum(neg_values) / len(neg_values) if neg_values else 0
    final_score = avg_pos - avg_neg

    overall_text = " ".join(pos_words + neg_words)
    pos_text = " ".join(pos_words)
    neg_text = " ".join(neg_words)
    
    # Calculate Overall Label & Confidence
    total_comments = len(all_comments)
    overall_label = max(sentiment_counts, key=sentiment_counts.get)
    
    start_confidence = "Needs Review"
    if total_comments > 0:
        max_val = sentiment_counts[overall_label]
        if (max_val / total_comments) > 0.5:
            start_confidence = "High Confidence"

    # Generate Bar Chart (Now safely after counts are ready)
    barchart_b64 = make_sentiment_barchart(sentiment_counts)
    
    
    # Sort for Manual Review (High confidence first)
    detailed_results.sort(key=lambda x: x['confidence'], reverse=True)
    
    # Store for Export - USE SERVER SIDE CACHE
    analysis_id = str(uuid.uuid4())
    ANALYSIS_CACHE[analysis_id] = {
        'results': detailed_results,
        'metrics': {
            'total': total_comments,
            'overall': overall_label,
            'counts': sentiment_counts,
            'themes': theme_counts,
            'pos_words': pos_words[:10],
            'neg_words': neg_words[:10],
            'chart_barchart': barchart_b64
        },
        'confidence': start_confidence
    }
    
    # Store ID in session instead of massive data blob
    session['analysis_id'] = analysis_id

    # Split for Frontend Lists
    review_lists = {
        "POSITIVE": [x for x in detailed_results if x['label'] == "POSITIVE"],
        "NEGATIVE": [x for x in detailed_results if x['label'] == "NEGATIVE"],
        "NEUTRAL": [x for x in detailed_results if x['label'] == "NEUTRAL"]
    }

    return jsonify({
        "final_score": round(final_score, 3),
        "avg_pos_score": round(avg_pos, 3),
        "avg_neg_score": round(avg_neg, 3),
        "total_comments": total_comments,
        "overall_label": overall_label,
        "confidence_level": start_confidence,
        "sentiment_counts": sentiment_counts,
        "theme_counts": theme_counts,
        "review_lists": review_lists,
        "overall_wc": make_wordcloud_base64(overall_text) if overall_text else "",
        "pos_wc": make_wordcloud_base64(pos_text) if pos_text else "",
        "neg_wc": make_wordcloud_base64(neg_text) if neg_text else "",
        "chart_barchart": barchart_b64
    })

@app.route('/download/csv')
def download_csv():
    # Retrieve from cache
    analysis_id = session.get('analysis_id')
    cached_data = ANALYSIS_CACHE.get(analysis_id)
    
    if not cached_data:
        return "No data available (Session expired or server restarted)", 400
        
    data = cached_data['results']
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Comment", "Sentiment", "Score", "Theme", "Confidence"])
    for row in data:
        writer.writerow([row['text'], row['label'], row['score'], row['theme'], row['confidence']])
    
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=sentiment_report.csv"}
    )

@app.route('/download/pdf')
def download_pdf():
    # Retrieve from cache
    analysis_id = session.get('analysis_id')
    cached_data = ANALYSIS_CACHE.get(analysis_id)
    
    if not cached_data:
        return "No data available (Session expired or server restarted)", 400

    data = cached_data['results']
    metrics = cached_data['metrics']
    confidence = cached_data['confidence']
    
    # Get high impact comments (top 10)
    comments = data[:10]
    
    # Prepare HTML
    html_content = render_template(
        'report.html',
        metrics=metrics,
        comments=comments,
        chart=metrics.get('chart_barchart', ''),
        confidence=confidence,
        date=datetime.now().strftime("%Y-%m-%d %H:%M")
    )
    
    # Generate PDF using xhtml2pdf
    pdf_buffer = io.BytesIO()
    pisa_status = pisa.CreatePDF(html_content, dest=pdf_buffer)
    
    if pisa_status.err:
        return f"PDF generation error: {pisa_status.err}", 500

    return Response(
        pdf_buffer.getvalue(),
        mimetype='application/pdf',
        headers={'Content-Disposition': 'attachment;filename=sentiment_report.pdf'}
    )

# ---------- run ----------
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
