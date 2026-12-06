# 📄 AI Resume Parser & Job Match Analyzer

A beginner-friendly Python project that parses a resume, extracts key information,
and compares it with a job description to calculate a match score.

Built specifically for learning and interview preparation.

---

## 🎯 What This Project Does

1. You upload a **PDF resume** (or a `.txt` file for testing).
2. The app **extracts text** from it using PyPDF2.
3. It finds your **name, email, and phone number** using regex.
4. It identifies **skills** from a predefined list (Python, Django, SQL, etc.).
5. You **paste a job description** into the app.
6. It extracts the **required skills** from the job description.
7. It finds **matching skills** and **missing skills**.
8. It calculates a **TF-IDF cosine similarity** score between both texts.
9. It produces a **final score out of 10** using a weighted formula.
10. It gives a **recommendation**: Strong Match, Good Match, Average Match, or Poor Match.

---

## 💡 Why This Project Is Useful

- Helps job seekers understand how well their resume fits a specific job.
- Teaches real-world NLP concepts (text preprocessing, TF-IDF, cosine similarity).
- Demonstrates how to build an end-to-end ML pipeline using only Python.
- Great project to discuss in technical interviews at beginner/intermediate level.

---

## 🛠️ Technologies Used

| Library | Purpose |
|---|---|
| **Python 3.10+** | Core programming language |
| **Streamlit** | Web UI — turns Python scripts into web apps |
| **PyPDF2** | Reads and extracts text from PDF files |
| **NLTK** | NLP toolkit — tokenization, stopwords, lemmatization |
| **Scikit-learn** | TF-IDF vectorizer and cosine similarity |
| **Pandas** | (Available for data handling extensions) |
| **NumPy** | Numerical operations |
| **Matplotlib** | Simple bar chart visualization |

---

## 📁 Project Structure

```
resume-parser-ai/
│
├── app.py                  ← Main Streamlit application (UI + orchestration)
├── resume_parser.py        ← PDF text extraction + name/email/phone extraction
├── text_preprocessing.py   ← NLTK-based text cleaning pipeline
├── matcher.py              ← Skill matching + TF-IDF cosine similarity + scoring
├── skills.py               ← Predefined skills list + extract_skills() function
├── requirements.txt        ← Python dependencies
├── README.md               ← This file
│
└── sample_data/
    ├── sample_resume.txt   ← Sample resume for testing (use as .txt upload)
    └── sample_job.txt      ← Sample job description for testing
```

---

## ⚙️ Installation & Setup

### Step 1: Clone or Download the Project

```bash
# If you have git:
git clone <your-repo-url>
cd resume-parser-ai

# Or just download and extract the ZIP, then navigate to the folder
cd resume-parser-ai
```

### Step 2: Create a Virtual Environment

A virtual environment keeps your project's dependencies separate from your system Python.

```bash
python -m venv venv
```

### Step 3: Activate the Virtual Environment

**On macOS/Linux:**
```bash
source venv/bin/activate
```

**On Windows:**
```bash
venv\Scripts\activate
```

You should see `(venv)` at the start of your terminal prompt.

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required libraries. NLTK data (punkt, stopwords, wordnet) is
downloaded automatically the first time you run the app.

### Step 5: Run the Application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## 🧪 Testing with Sample Data

1. Run `streamlit run app.py`.
2. Click **Browse files** and upload `sample_data/sample_resume.txt`.
3. Open `sample_data/sample_job.txt`, copy its contents, and paste into the Job Description box.
4. Click **Analyze Resume**.
5. You should see a score around **7–9 / 10** since the sample resume is a strong match.

---

## 🔬 How the NLP Pipeline Works

### 1. Text Extraction (resume_parser.py)
PyPDF2 reads the uploaded PDF page by page and joins all pages into one string.
For text files, we simply read and decode the content.

### 2. Text Preprocessing (text_preprocessing.py)

Raw text is noisy. We clean it in several steps:

```
"Python Developer with 2+ years of experience developing REST APIs."
         ↓  lowercase
"python developer with 2+ years of experience developing rest apis."
         ↓  remove punctuation & numbers
"python developer with  years of experience developing rest apis"
         ↓  tokenize (split into words)
["python", "developer", "with", "years", "of", "experience", "developing", "rest", "apis"]
         ↓  remove stopwords ("with", "of" are removed)
["python", "developer", "years", "experience", "developing", "rest", "apis"]
         ↓  lemmatize (base form)
["python", "developer", "year", "experience", "develop", "rest", "api"]
```

**Stopwords** are common words (the, is, in, and, a...) that carry no meaningful information.
**Lemmatization** reduces words to their dictionary root: "developing" → "develop", "apis" → "api".

### 3. Skill Extraction (skills.py)
We maintain a list of ~80 common tech skills. We check if each skill name
appears in the text (case-insensitive). We also handle common aliases:
- "js" → "JavaScript"
- "ml" → "Machine Learning"
- "sklearn" → "Scikit-learn"

---

## 📐 What is TF-IDF?

**TF-IDF** stands for **Term Frequency – Inverse Document Frequency**.

It converts text into numbers so a computer can compare documents mathematically.

- **TF (Term Frequency):** How often does a word appear in this document?
  - "python" appears 5 times in a 100-word resume → TF = 5/100 = 0.05

- **IDF (Inverse Document Frequency):** How rare is this word across all documents?
  - Common words like "the" appear everywhere → low IDF (not important)
  - Rare words like "tensorflow" appear in fewer docs → high IDF (very important)

- **TF-IDF = TF × IDF**
  - A word that's common in THIS document but rare overall → gets a HIGH score
  - A word that appears everywhere → gets a LOW score

**Example:** In a resume, the word "python" gets a high TF-IDF score. The word "the" gets a very low score.

---

## 📐 What is Cosine Similarity?

After TF-IDF converts text into vectors (lists of numbers), we need to measure how **similar** two vectors are.

**Cosine Similarity** measures the angle between two vectors:
- Score = **1.0** → Vectors point in the same direction → texts are very similar
- Score = **0.0** → Vectors are perpendicular → texts share nothing in common
- Score = **0.5** → Somewhere in between

```
resume_vector     = [0.3, 0.0, 0.5, 0.2, ...]   (TF-IDF of resume)
job_desc_vector   = [0.4, 0.0, 0.3, 0.1, ...]   (TF-IDF of job description)

cosine_similarity = dot_product / (magnitude_A × magnitude_B)
```

We use `sklearn.metrics.pairwise.cosine_similarity` which handles all the math.

---

## 🧮 How Scoring Works

```
skill_score  = matched_skills / total_job_skills    ← (0.0 to 1.0)
similarity   = TF-IDF cosine similarity             ← (0.0 to 1.0)

final_score  = (skill_score × 7) + (similarity × 3)
```

**Why this weighting?**
- **70% skills** — If the job requires Python and you have Python, that's a direct match. Skills are the most concrete signal.
- **30% similarity** — TF-IDF captures experience descriptions, domain language, and soft context that the skills list might miss.

**Example:**
```
matched_skills = 8, total_job_skills = 10, similarity = 0.75

skill_score  = 8/10 = 0.80
final_score  = (0.80 × 7) + (0.75 × 3)
             = 5.6 + 2.25
             = 7.85  →  rounds to  7.9 / 10  →  "Good Match"
```

### Score Bands

| Score | Recommendation |
|---|---|
| 8.0 – 10.0 | ✅ Strong Match |
| 6.0 – 7.9  | 👍 Good Match |
| 4.0 – 5.9  | ⚠️ Average Match |
| 0.0 – 3.9  | ❌ Poor Match |

---

## 🔮 Future Improvements

Here's how you can extend this project after understanding it:

1. **Better name extraction** — Use spaCy's Named Entity Recognition (NER) to detect PERSON entities instead of picking the first line.
2. **Education extraction** — Use regex patterns to find degree names, university names, and graduation years.
3. **Experience extraction** — Parse years of experience using patterns like "3+ years", "2-4 years".
4. **More skills** — Expand the skills list or load it from a JSON/CSV file.
5. **Resume scoring breakdown** — Show a radar chart with multiple dimensions (skills, experience, education, keywords).
6. **Multiple resume comparison** — Upload several resumes and rank them for one job.
7. **Word embeddings** — Replace TF-IDF with sentence transformers or BERT embeddings for better semantic understanding.
8. **Export results** — Add a "Download Report as PDF" button.
9. **Job board integration** — Fetch job descriptions directly from Indeed or LinkedIn.

---

## 🤝 How to Explain This Project in an Interview

### The Pipeline (describe this step by step)

```
Resume PDF
    ↓
Text Extraction          (PyPDF2 reads each page, joins text)
    ↓
Text Preprocessing       (lowercase → tokenize → remove stopwords → lemmatize)
    ↓
Skill Extraction         (check predefined list against cleaned text)
    ↓
Job Description Input    (user pastes the job description)
    ↓
Job Skill Extraction     (same skill extraction on job text)
    ↓
Skill Matching           (set intersection for matched, set difference for missing)
    ↓
TF-IDF Vectorization     (convert both texts to numerical vectors)
    ↓
Cosine Similarity        (measure angle between resume vector & job vector)
    ↓
Weighted Score           (70% skill match + 30% text similarity → 0 to 10)
    ↓
Final Recommendation     (Strong / Good / Average / Poor Match)
```

---

### Why NLTK?

> "I used NLTK for text preprocessing — specifically for tokenization (splitting text into words), removing stopwords (common words like 'the', 'is', 'and' that carry no meaning), and lemmatization (reducing words to their root form, e.g., 'developing' becomes 'develop'). This cleaned text gives better TF-IDF results because the model focuses on meaningful words."

### Why TF-IDF?

> "TF-IDF stands for Term Frequency–Inverse Document Frequency. It converts text into numerical vectors. Words that appear frequently in one document but rarely across all documents get a high score — which means they're important to that document. I used `TfidfVectorizer` from scikit-learn to convert the resume and job description into these vectors."

### Why Cosine Similarity?

> "Once I have two TF-IDF vectors — one for the resume and one for the job description — I need to measure how similar they are. Cosine similarity measures the angle between two vectors. A score of 1.0 means identical; 0.0 means nothing in common. It works well for text comparison because it's not affected by the length of the document."

### Why Skill Matching on Top of TF-IDF?

> "TF-IDF gives an overall text similarity, but it might give a high score even if the candidate has totally different skills. Explicit skill matching directly answers: 'Does the resume have Python? Does it have Django?' That's a concrete, explainable result. Combining both gives a more robust final score."

### Why Streamlit?

> "Streamlit lets me build a web application with only Python. I don't need HTML, CSS, or JavaScript. It's perfect for data science and ML projects where the goal is to demonstrate functionality, not build a production-grade frontend."

---

## 📝 Known Limitations

- **Name extraction is basic** — It takes the first meaningful line of the resume. It works for most standard resumes but can fail if the resume starts with a header or objective statement.
- **Skill list is fixed** — We only detect skills in our predefined list. Domain-specific or niche skills may be missed.
- **Scanned PDFs** — PyPDF2 cannot extract text from image-based or scanned PDFs. The resume must be a text-based PDF.
- **No experience parsing** — We don't extract years of experience or education details (this is a beginner project).

---

*Built with Python 🐍 | Designed for learning 🎓*
