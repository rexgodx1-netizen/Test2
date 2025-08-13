from flask import Flask, request, render_template_string
import openai
import sqlite3
from datetime import datetime
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation

API_KEY = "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"  # <-- Replace with your API key
openai.api_key = API_KEY

def create_database():
    conn = sqlite3.connect('interactions.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS interactions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  question TEXT NOT NULL,
                  answer TEXT NOT NULL,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

def add_interaction(question, answer):
    conn = sqlite3.connect('interactions.db')
    c = conn.cursor()
    c.execute("INSERT INTO interactions (question, answer) VALUES (?, ?)", (question, answer))
    conn.commit()
    conn.close()

def get_all_interactions():
    conn = sqlite3.connect('interactions.db')
    c = conn.cursor()
    c.execute("SELECT * FROM interactions")
    data = c.fetchall()
    conn.close()
    return data

def get_answer(question):
    response = openai.Completion.create(
        engine="gpt-3.5-turbo-instruct",
        prompt=question,
        temperature=0.7,
        max_tokens=1000
    )
    return response.choices[0].text.strip()

def analyze_topics():
    interactions = get_all_interactions()
    if not interactions:
        return []
    questions = [q[1] for q in interactions]
    vectorizer = CountVectorizer(stop_words='english')
    X = vectorizer.fit_transform(questions)
    lda = LatentDirichletAllocation(n_components=3, random_state=42)
    lda.fit(X)
    topics = []
    for idx, topic in enumerate(lda.components_):
        terms = [vectorizer.get_feature_names_out()[i] for i in topic.argsort()[-5:]]
        topics.append(f"Topic {idx+1}: {', '.join(terms)}")
    return topics

app = Flask(__name__)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>WormGPT Web</title>
    <style>
        body { font-family: Arial; padding: 20px; background: #f4f4f4; }
        .chat-box { background: white; padding: 20px; border-radius: 8px; max-width: 600px; margin: auto; }
        textarea, button { width: 100%; padding: 10px; margin-top: 10px; }
        .history { background: #eee; padding: 10px; margin-top: 20px; border-radius: 8px; }
    </style>
</head>
<body>
    <div class="chat-box">
        <h2>WormGPT Web</h2>
        <form method="POST">
            <textarea name="question" placeholder="Ask something..."></textarea>
            <button type="submit">Send</button>
        </form>
        {% if answer %}
            <h3>Answer:</h3>
            <p>{{ answer }}</p>
        {% endif %}
        {% if topics %}
            <div class="history">
                <h3>Detected Topics</h3>
                <ul>
                    {% for t in topics %}
                        <li>{{ t }}</li>
                    {% endfor %}
                </ul>
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    answer = None
    topics = None
    if request.method == "POST":
        question = request.form.get("question")
        if question:
            answer = get_answer(question)
            add_interaction(question, answer)
            topics = analyze_topics()
    return render_template_string(HTML_TEMPLATE, answer=answer, topics=topics)

if __name__ == "__main__":
    create_database()
    app.run(host="0.0.0.0", port=5000)
