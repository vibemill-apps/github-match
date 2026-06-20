import os
import math
import sqlite3
from collections import defaultdict
from flask import Flask, render_template, request, jsonify, session
from lib.catalog import catalog_items

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# ---------- Database Setup ----------
def init_db():
    conn = sqlite3.connect('feedback.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS feedback (
        user_id TEXT,
        item_id INTEGER,
        rating INTEGER,  -- 1 for like, -1 for dislike
        PRIMARY KEY (user_id, item_id)
    )''')
    conn.commit()
    conn.close()

init_db()

# ---------- TF-IDF Implementation ----------
def tokenize(text):
    return text.lower().split()

def compute_tf(doc):
    tf = defaultdict(int)
    tokens = tokenize(doc)
    for t in tokens:
        tf[t] += 1
    length = len(tokens)
    if length > 0:
        for t in tf:
            tf[t] /= length
    return tf

def compute_idf(docs):
    idf = defaultdict(float)
    n = len(docs)
    for doc in docs:
        tokens = set(tokenize(doc))
        for t in tokens:
            idf[t] += 1
    for t in idf:
        idf[t] = math.log(n / idf[t]) if idf[t] > 0 else 0
    return idf

def tfidf_vector(doc, idf):
    tf = compute_tf(doc)
    vec = {}
    for t, tfval in tf.items():
        vec[t] = tfval * idf.get(t, 0)
    return vec

def cosine_similarity(vec1, vec2):
    dot = sum(vec1.get(k, 0) * vec2.get(k, 0) for k in set(vec1) | set(vec2))
    norm1 = math.sqrt(sum(v**2 for v in vec1.values()))
    norm2 = math.sqrt(sum(v**2 for v in vec2.values()))
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot / (norm1 * norm2)

# ---------- User preferences and feedback weighting ----------
def get_user_feedback(user_id):
    conn = sqlite3.connect('feedback.db')
    c = conn.cursor()
    c.execute('SELECT item_id, rating FROM feedback WHERE user_id = ?', (user_id,))
    rows = c.fetchall()
    conn.close()
    return {item_id: rating for item_id, rating in rows}

def add_feedback(user_id, item_id, rating):
    conn = sqlite3.connect('feedback.db')
    c = conn.cursor()
    c.execute('''INSERT OR REPLACE INTO feedback (user_id, item_id, rating)
                 VALUES (?, ?, ?)''', (user_id, item_id, rating))
    conn.commit()
    conn.close()

# Build weighted query from user preferences and feedback
def build_query(skills, time, user_id):
    base_query = skills + [time]
    feedback = get_user_feedback(user_id)
    # Boost liked tags, penalize disliked tags
    boosted = []
    penalized = []
    for item_id, rating in feedback.items():
        item = next((i for i in catalog_items if i['id'] == item_id), None)
        if item:
            if rating == 1:
                boosted.extend(item['tags'])
            elif rating == -1:
                penalized.extend(item['tags'])
    query = base_query + boosted
    # Optionally penalize: we'll subtract similarity with penalized terms later
    return query, list(set(penalized))

def recommend(user_skills, user_time, user_id):
    query, penalized_tags = build_query(user_skills, user_time, user_id)
    # Build corpus: all item descriptions + tags + title
    docs = []
    for item in catalog_items:
        doc_text = f"{item['title']} {' '.join(item['tags'])} {item['description']}"
        docs.append(doc_text)
    idf = compute_idf(docs)
    query_text = ' '.join(query)
    query_vec = tfidf_vector(query_text, idf)
    
    scored = []
    for i, item in enumerate(catalog_items):
        item_vec = tfidf_vector(docs[i], idf)
        sim = cosine_similarity(query_vec, item_vec)
        # Penalize if item contains penalized tags
        penalty = 0.2 if any(tag in item['tags'] for tag in penalized_tags) else 0
        score = sim - penalty
        # Boost if user liked similar item (tags overlap)
        feedback = get_user_feedback(user_id)
        liked_tags = []
        for liked_id, rating in feedback.items():
            if rating == 1:
                liked_item = next((x for x in catalog_items if x['id'] == liked_id), None)
                if liked_item:
                    liked_tags.extend(liked_item['tags'])
        overlap = len(set(item['tags']) & set(liked_tags))
        score += 0.1 * overlap
        scored.append((score, item))
    
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:10]

# ---------- Routes ----------
@app.route('/', methods=['GET', 'POST'])
def index():
    if 'user_id' not in session:
        session['user_id'] = os.urandom(8).hex()
    
    if request.method == 'POST':
        skills = request.form.getlist('skills')
        time_commitment = request.form.get('time')
        results = recommend(skills, time_commitment, session['user_id'])
        # Prepare feedback state for each result
        feedback_map = get_user_feedback(session['user_id'])
        result_list = []
        for score, item in results:
            explanation = item['explanation']
            if 'OPENAI_API_KEY' in os.environ:
                # Optional LLM explanation - not implemented for brevity
                pass
            result_list.append({
                'item': item,
                'score': round(score, 3),
                'explanation': explanation,
                'user_rating': feedback_map.get(item['id'], 0)
            })
        return render_template('index.html', results=result_list, skills=skills, time=time_commitment)
    
    return render_template('index.html', results=None)

@app.route('/feedback', methods=['POST'])
def feedback():
    if 'user_id' not in session:
        return jsonify({'status': 'error', 'message': 'No session'}), 400
    data = request.get_json()
    item_id = data.get('item_id')
    rating = data.get('rating')  # 1 or -1 or 0 to remove
    if rating == 0:
        # remove feedback
        conn = sqlite3.connect('feedback.db')
        c = conn.cursor()
        c.execute('DELETE FROM feedback WHERE user_id = ? AND item_id = ?', (session['user_id'], item_id))
        conn.commit()
        conn.close()
    else:
        add_feedback(session['user_id'], item_id, rating)
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True)
