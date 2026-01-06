# RecruitAI - Intelligent Resume Parser & Ranker

**RecruitAI** is a local, Flask-based web application designed to streamline the recruitment process. It allows HR professionals to define a specific Job Description (JD), upload candidate resumes (PDF), and instantly receive a parsed summary along with an AI-calculated "Match Score."

![Project Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Framework](https://img.shields.io/badge/Framework-Flask-orange)

## 🚀 Key Features

* **📄 PDF Parsing:** Extracts text from PDF resumes using `pdfplumber`.
* **🧠 Intelligent Extraction:** Uses NLP (`Spacy`) and Regex to identify:
    * Candidate Name, Email, Phone.
    * Hard & Soft Skills.
    * Work Experience & Dates.
    * Education History.
* **📊 Match Scoring:** Calculates a similarity percentage between the Resume and the Job Description using **Cosine Similarity** (Scikit-Learn).
* **📂 Shortlisting System:** One-click "Approve" moves candidates to a `shortlisted` folder.
* **⬇️ Export Options:** Download parsed data as **JSON** or **CSV**.
* **🛡️ Robust Error Handling:** Prevents server crashes on bad file uploads.

---

## 🛠️ Installation & Setup

Follow these steps to get the project running on your local machine.

### 1. Prerequisites
Ensure you have Python installed.

### 2. Clone/Download the Project
Download the source code and navigate to the project folder.

### 3. Install Dependencies
Run the following command to install Flask, PDF parsing, and AI libraries:
```bash
pip install flask pdfplumber spacy scikit-learn werkzeug

Run the application: python app.py