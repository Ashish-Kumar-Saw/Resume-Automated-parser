import os
import re
import json
import csv
import io
import shutil
import uuid
import traceback
import pdfplumber
import spacy
from flask import Flask, render_template, request, redirect, url_for, send_file, Response, make_response
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime

# --- 1. SETUP & CONFIG ---
app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads', 'temp')
FINAL_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads', 'shortlisted')

app.config['TEMP_FOLDER'] = TEMP_FOLDER
app.config['FINAL_FOLDER'] = FINAL_FOLDER

os.makedirs(TEMP_FOLDER, exist_ok=True)
os.makedirs(FINAL_FOLDER, exist_ok=True)

# Load NLP
try:
    nlp = spacy.load("en_core_web_sm")
except:
    print("WARNING: Spacy model not found. Run: python -m spacy download en_core_web_sm")
    nlp = None

# Global Memory for JD
APP_MEMORY = {
    "jd_text": None,
    "jd_locked": False,
    "last_parsed": None 
}

# --- 2. ADVANCED PARSING LOGIC ---

def extract_text(pdf_path):
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted: text += extracted + "\n"
    except Exception as e:
        print(f"Error extracting text: {e}")
    return text

def parse_resume_advanced(text):
    """
    Extracts detailed fields: Personal, Experience, Education, Skills, etc.
    """
    data = {
        "personal": {
            "name": "Candidate", "email": None, "phone": None, 
            "location": None, "linkedin": None, "github": None, 
            "summary": None
        },
        "experience": [],  # List of {title, company, dates, description}
        "education": [],   # List of {degree, institution, dates}
        "skills": {
            "hard": [], "soft": [], "tools": []
        },
        "certifications": []
    }
    
    if not text: return data

    clean_text = text.replace('\n', '  ')
    
    # --- A. PERSONAL DETAILS ---
    # Email
    email_match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)
    if email_match: data["personal"]["email"] = email_match.group(0)

    # Phone
    phone_match = re.search(r'(\+?\d{1,3}[-.\s]?)?(\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}', text)
    if phone_match: data["personal"]["phone"] = phone_match.group(0)

    # URLs
    if "linkedin.com" in text: data["personal"]["linkedin"] = "LinkedIn Profile Detected"
    if "github.com" in text: data["personal"]["github"] = "GitHub Profile Detected"

    # Name (Heuristic: First Person Entity or First Line)
    if nlp:
        try:
            doc = nlp(text[:1000])
            for ent in doc.ents:
                if ent.label_ == "PERSON" and len(ent.text.split()) >= 2:
                    data["personal"]["name"] = ent.text
                    break
        except Exception as e:
            print(f"NLP Error: {e}")
    
    # --- B. SKILLS EXTRACTION ---
    # Define keywords (In a real app, load this from a DB)
    skill_db = {
        "hard": ["python", "java", "sql", "javascript", "react", "angular", "aws", "docker", "kubernetes", "linux", "c++", "c#", "html", "css", "flask", "django"],
        "soft": ["leadership", "communication", "teamwork", "problem solving", "agile", "scrum", "mentoring"],
        "tools": ["git", "jira", "excel", "power bi", "tableau", "jenkins"]
    }
    
    text_lower = text.lower()
    for category, keywords in skill_db.items():
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                if kw.title() not in data["skills"][category]:
                    data["skills"][category].append(kw.title())

    # --- C. SECTION SEGMENTATION (Logic to split Education/Experience) ---
    # This is a basic rule-based segmenter. 
    lines = text.split('\n')
    current_section = None
    
    for line in lines:
        line_strip = line.strip().upper()
        
        # Detect Headers
        if "EXPERIENCE" in line_strip or "WORK HISTORY" in line_strip:
            current_section = "experience"
            continue
        elif "EDUCATION" in line_strip or "ACADEMIC" in line_strip:
            current_section = "education"
            continue
        elif "SKILLS" in line_strip or "CERTIFICATIONS" in line_strip:
            current_section = "other"
            continue
            
        # Capture Data
        if current_section == "experience":
            # Heuristic: Lines with dates (e.g., 2020 - 2022) are usually Job Headers
            if re.search(r'\d{4}', line):
                # This is likely a Job Title / Company line
                dates = re.search(r'(\d{4}.{1,3}\d{4})|(\d{4}.{1,3}Present)', line, re.IGNORECASE)
                data["experience"].append({
                    "raw_text": line.strip(),
                    "dates": dates.group(0) if dates else "Unknown",
                    "description": ""
                })
            elif len(data["experience"]) > 0:
                # Add description to last added job
                job = data["experience"][-1]
                job["description"] += line.strip() + " "

        elif current_section == "education":
            if re.search(r'\d{4}', line) or "Bachelor" in line or "Master" in line or "B.Tech" in line:
                data["education"].append({"raw_text": line.strip()})

    return data

def calculate_similarity(resume_text, jd_text):
    if not resume_text or not jd_text: return 0.0
    try:
        cv = CountVectorizer(stop_words='english')
        count_matrix = cv.fit_transform([resume_text, jd_text])
        return round(cosine_similarity(count_matrix)[0][1] * 100, 1)
    except Exception as e:
        print(f"Similarity Error: {e}")
        return 0.0

# --- 3. ROUTES ---

@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    try:
        if request.method == 'POST':
            # JD LOGIC
            if 'set_jd_action' in request.form:
                jd_input = request.form.get('jd_text')
                if jd_input:
                    APP_MEMORY['jd_text'] = jd_input
                    APP_MEMORY['jd_locked'] = True
                return redirect(url_for('index'))

            elif 'reset_jd_action' in request.form:
                APP_MEMORY['jd_text'] = None
                APP_MEMORY['jd_locked'] = False
                return redirect(url_for('index'))

            # UPLOAD LOGIC
            elif 'resume_file' in request.files:
                file = request.files['resume_file']
                if file.filename != '':
                    # Robust Extension Extraction
                    filename_parts = file.filename.rsplit('.', 1)
                    ext = filename_parts[1].lower() if len(filename_parts) > 1 else 'pdf'
                    
                    unique_name = f"{uuid.uuid4().hex[:8]}.{ext}"
                    filepath = os.path.join(app.config['TEMP_FOLDER'], unique_name)
                    file.save(filepath)
                    
                    # Analyze
                    resume_text = extract_text(filepath)
                    jd_text = APP_MEMORY.get('jd_text') # Safe get
                    
                    score = calculate_similarity(resume_text, jd_text)
                    
                    # Full Parsing
                    parsed_data = parse_resume_advanced(resume_text)
                    
                    # Save parsed data to memory (for export)
                    APP_MEMORY['last_parsed'] = parsed_data
                    
                    result = {
                        "score": score,
                        "data": parsed_data,
                        "filename": unique_name
                    }
                    
    except Exception as e:
        print("CRITICAL ERROR in index:")
        traceback.print_exc() # Prints the full error to your console
        return f"An error occurred: {str(e)} <br><a href='/'>Go Back</a>", 500

    return render_template('dashboard.html', jd_locked=APP_MEMORY['jd_locked'], result=result)

@app.route('/shortlist/<filename>')
def shortlist(filename):
    try:
        src = os.path.join(app.config['TEMP_FOLDER'], filename)
        dst = os.path.join(app.config['FINAL_FOLDER'], filename)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            return send_file(dst, as_attachment=True)
        return "File not found", 404
    except Exception as e:
        return str(e), 500

# --- EXPORT ROUTES ---

@app.route('/export/json')
def export_json():
    data = APP_MEMORY.get('last_parsed')
    if not data: return "No data to export", 400
    
    json_str = json.dumps(data, indent=4)
    return Response(json_str, mimetype='application/json', headers={"Content-disposition": "attachment; filename=resume_data.json"})

@app.route('/export/csv')
def export_csv():
    data = APP_MEMORY.get('last_parsed')
    if not data: return "No data to export", 400

    # Flatten data for CSV
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['Name', 'Email', 'Phone', 'Skills', 'Top Job', 'Education'])
    
    skills = ", ".join(data['skills']['hard'][:5])
    
    # Safe access for list index
    job = data['experience'][0]['raw_text'] if data['experience'] else "N/A"
    edu = data['education'][0]['raw_text'] if data['education'] else "N/A"
    
    cw.writerow([
        data['personal']['name'],
        data['personal']['email'],
        data['personal']['phone'],
        skills,
        job,
        edu
    ])
    
    output = make_response(si.getvalue())
    output.headers["Content-Disposition"] = "attachment; filename=resume_summary.csv"
    output.headers["Content-type"] = "text/csv"
    return output

if __name__ == '__main__':
    # Ensure templates folder exists and is found
    # NOTE: dashboard.html MUST be inside a folder named 'templates'
    app.run(debug=True, port=5000)