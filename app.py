import sqlite3
import pickle
from flask import Flask, render_template, request, redirect, url_for
from google import genai

app = Flask(__name__)

# Initialize Google Gemini Client
client = genai.Client(api_key="AQ.Ab8RN6J5gzQyBysZE-kW-jx0jfWCF3-i19ZGOJdA6krJlvHf5Q")

# Load trained Random Forest ML model
with open('approval_model.pkl', 'rb') as f:
    ml_model = pickle.load(f)

# Create SQLite database table automatically on startup
def init_db():
    conn = sqlite3.connect('portal.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    applicant_name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    amount REAL NOT NULL,
                    urgency INTEGER NOT NULL,
                    description TEXT NOT NULL,
                    ml_prediction TEXT NOT NULL,
                    ai_summary TEXT NOT NULL,
                    status TEXT DEFAULT 'Pending'
                )''')
    conn.commit()
    conn.close()

init_db()

# Route 1: Applicant Request Submission Page
@app.route('/', methods=['GET', 'POST'])
def submit_request():
    if request.method == 'POST':
        name = request.form['name']
        dept = request.form['department']
        amount = float(request.form['amount'])
        urgency = int(request.form['urgency'])
        desc = request.form['description']

        # 1. Machine Learning Risk Classification
        pred = ml_model.predict([[amount, urgency, 0]])[0]
        if pred == 1:
            ml_label = "Low Risk - Fast Track"
        else:
            ml_label = "High Value/Urgency - Needs Deep Review"

        # 2. Generative AI Executive Summary & Missing Info Audit
        prompt = f"""
        You are an assistive approval advisor for institutional stakeholders.
        Analyze this approval request:
        - Department: {dept}
        - Requested Budget: ₹{amount}
        - Urgency Level: {urgency}/5
        - Proposal Justification: {desc}

        Provide:
        1. A concise 2-sentence executive summary.
        2. A bullet list of any missing details (like vendor quotes, timelines, cost breakdown) or red flags.
        """
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            ai_notes = response.text
        except Exception as e:
            ai_notes = f"AI Summary unavailable (Check API key/network): {str(e)}"

        # 3. Save everything to SQLite database
        conn = sqlite3.connect('portal.db')
        c = conn.cursor()
        c.execute('''INSERT INTO requests 
                     (applicant_name, department, amount, urgency, description, ml_prediction, ai_summary)
                     VALUES (?, ?, ?, ?, ?, ?, ?)''',
                  (name, dept, amount, urgency, desc, ml_label, ai_notes))
        conn.commit()
        conn.close()

        return redirect(url_for('dashboard'))

    return render_template('submit.html')

# Route 2: Stakeholder Assistive Dashboard
@app.route('/dashboard')
def dashboard():
    conn = sqlite3.connect('portal.db')
    conn.row_factory = sqlite3.Row
    rows = conn.execute('SELECT * FROM requests ORDER BY id DESC').fetchall()
    conn.close()
    return render_template('dashboard.html', requests=rows)

# Route 3: Human-in-the-Loop Approve / Reject Action
@app.route('/action/<int:req_id>/<decision>')
def take_action(req_id, decision):
    if decision in ['Approved', 'Rejected']:
        conn = sqlite3.connect('portal.db')
        c = conn.cursor()
        c.execute('UPDATE requests SET status = ? WHERE id = ?', (decision, req_id))
        conn.commit()
        conn.close()
    return redirect(url_for('dashboard'))

if __name__ == '__main__':
    app.run(debug=True)