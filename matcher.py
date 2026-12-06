# matcher.py
# This file contains the core matching logic:
#   1. Skill-based matching (which skills match, which are missing)
#   2. TF-IDF + Cosine Similarity (how similar are the two texts overall)
#   3. Final score calculation using a weighted formula

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ─────────────────────────────────────────────────────────────
# SKILL MATCHING
# ─────────────────────────────────────────────────────────────

def match_skills(resume_skills, job_skills):
    """
    Compare resume skills against job description skills.

    Args:
        resume_skills (list): Skills extracted from the resume.
        job_skills    (list): Skills required by the job description.

    Returns:
        dict: A dictionary with:
            - matched_skills  : skills present in both resume and job
            - missing_skills  : skills required by job but missing in resume
    """
    # Convert both lists to sets for easy comparison
    resume_set = set(resume_skills)
    job_set = set(job_skills)

    # Intersection = skills that appear in BOTH resume and job
    matched = sorted(list(resume_set.intersection(job_set)))

    # Difference = skills in the job but NOT in the resume
    missing = sorted(list(job_set.difference(resume_set)))

    return {
        "matched_skills": matched,
        "missing_skills": missing,
    }


# ─────────────────────────────────────────────────────────────
# TF-IDF + COSINE SIMILARITY
# ─────────────────────────────────────────────────────────────

def calculate_similarity(resume_text, job_text):
    """
    Calculate how similar the resume and job description are
    using TF-IDF vectors and cosine similarity.

    ── What is TF-IDF? ──────────────────────────────────────
    TF-IDF stands for Term Frequency–Inverse Document Frequency.
    It converts text into numbers (vectors) where:
      - TF  (Term Frequency)          : how often a word appears in a document
      - IDF (Inverse Document Freq.)  : how rare a word is across all documents
    Words that appear a lot in one doc but rarely across docs get a HIGH score.
    Common words like "the", "is" get a LOW score.

    ── What is Cosine Similarity? ───────────────────────────
    Imagine two texts converted into vectors (arrows in space).
    Cosine similarity measures the angle between those two arrows.
      - Score = 1.0 → texts are identical (angle = 0°)
      - Score = 0.0 → texts share no words at all (angle = 90°)
    It's great for comparing documents regardless of their length.

    Args:
        resume_text (str): Preprocessed resume text.
        job_text    (str): Preprocessed job description text.

    Returns:
        float: Similarity score between 0.0 and 1.0.
               Returns 0.0 if either text is empty.
    """
    # Handle empty inputs gracefully
    if not resume_text or not job_text:
        return 0.0

    try:
        # TfidfVectorizer converts text to a matrix of TF-IDF features
        # We give it BOTH texts at once so they share the same vocabulary
        vectorizer = TfidfVectorizer()

        # fit_transform: learn the vocabulary AND convert texts to vectors
        tfidf_matrix = vectorizer.fit_transform([resume_text, job_text])

        # tfidf_matrix[0] = resume vector
        # tfidf_matrix[1] = job description vector
        # cosine_similarity returns a 2D matrix; we want [0][1]
        similarity_score = cosine_similarity(
            tfidf_matrix[0],   # resume vector
            tfidf_matrix[1]    # job description vector
        )[0][0]

        # Clamp the value between 0 and 1 (just in case of floating point quirks)
        return float(max(0.0, min(1.0, similarity_score)))

    except Exception as e:
        print(f"Error calculating similarity: {e}")
        return 0.0


# ─────────────────────────────────────────────────────────────
# FINAL SCORE CALCULATION
# ─────────────────────────────────────────────────────────────

def calculate_final_score(matched_skills, total_job_skills, similarity_score):
    """
    Calculate the final resume-job match score (0 to 10).

    Formula:
        skill_score  = matched_skills / total_job_skills  (0.0 to 1.0)
        final_score  = (skill_score × 7) + (similarity_score × 3)

    Why this formula?
        - Skills are weighted 70% because explicit skill matching directly
          tells us if the candidate has what the job needs.
        - Text similarity is weighted 30% because it captures context,
          experience descriptions, and domain language.

    Args:
        matched_skills   (int): Number of skills that matched.
        total_job_skills (int): Total number of skills required by the job.
        similarity_score (float): TF-IDF cosine similarity (0.0 to 1.0).

    Returns:
        float: Final score between 0.0 and 10.0, rounded to 1 decimal place.
    """
    # Handle edge case: if job has no recognized skills, use only similarity
    if total_job_skills == 0:
        final_score = similarity_score * 10
    else:
        # Calculate skill match ratio (0.0 to 1.0)
        skill_ratio = matched_skills / total_job_skills

        # Weighted formula: 70% skill match + 30% text similarity
        # Both skill_ratio and similarity_score are 0–1, so:
        #   skill_ratio × 7   gives a value from 0 to 7
        #   similarity × 3    gives a value from 0 to 3
        #   total             gives a value from 0 to 10
        final_score = (skill_ratio * 7) + (similarity_score * 3)

    # Round to 1 decimal place and clamp between 0 and 10
    return round(min(10.0, max(0.0, final_score)), 1)


def get_recommendation(score):
    """
    Convert a numeric score into a human-readable recommendation.

    Score bands:
        8.0 – 10.0  →  Strong Match   ✅
        6.0 –  7.9  →  Good Match     👍
        4.0 –  5.9  →  Average Match  ⚠️
        0.0 –  3.9  →  Poor Match     ❌

    Args:
        score (float): Final score from calculate_final_score().

    Returns:
        tuple: (label str, emoji str, color str for Streamlit)
    """
    if score >= 8.0:
        return "Strong Match", "✅", "green"
    elif score >= 6.0:
        return "Good Match", "👍", "blue"
    elif score >= 4.0:
        return "Average Match", "⚠️", "orange"
    else:
        return "Poor Match", "❌", "red"
