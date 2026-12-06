# app.py
# ─────────────────────────────────────────────────────────────
# AI Resume Parser & Job Match Analyzer
# Main Streamlit application file
#
# Run this with:  streamlit run app.py
#
# This file brings together all the other modules:
#   - resume_parser.py  → extract text, name, email, phone
#   - text_preprocessing.py → clean the text
#   - skills.py         → extract skills from text
#   - matcher.py        → compare resume vs job description
# ─────────────────────────────────────────────────────────────

import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
import numpy as np

# Import our custom modules
from resume_parser import (
    extract_text_from_pdf,
    extract_text_from_txt,
    extract_email,
    extract_phone,
    extract_name,
)
from text_preprocessing import preprocess_text
from skills import extract_skills
from matcher import match_skills, calculate_similarity, calculate_final_score, get_recommendation

# Use a non-interactive matplotlib backend (required for Streamlit)
matplotlib.use("Agg")


# ─────────────────────────────────────────────────────────────
# PAGE CONFIGURATION
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Resume Parser",
    page_icon="📄",
    layout="wide",
)


# ─────────────────────────────────────────────────────────────
# HELPER: CREATE BAR CHART
# ─────────────────────────────────────────────────────────────
def create_skills_chart(matched_count, missing_count):
    """
    Create a simple horizontal bar chart comparing matched vs missing skills.

    Args:
        matched_count (int): Number of matched skills.
        missing_count (int): Number of missing skills.

    Returns:
        matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=(6, 2.5))

    categories = ["Matched Skills", "Missing Skills"]
    values = [matched_count, missing_count]
    colors = ["#2ecc71", "#e74c3c"]  # green for matched, red for missing

    # Create horizontal bars
    bars = ax.barh(categories, values, color=colors, height=0.4, edgecolor="white")

    # Add value labels inside/next to the bars
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.1,        # x position (just past the bar)
            bar.get_y() + bar.get_height() / 2,  # y position (middle of bar)
            str(val),
            va="center",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_xlabel("Number of Skills", fontsize=10)
    ax.set_title("Skills Match Overview", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(0, max(matched_count + missing_count + 1, 5))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    return fig


def create_score_gauge(score):
    """
    Create a simple horizontal score bar showing score out of 10.

    Args:
        score (float): The final match score (0–10).

    Returns:
        matplotlib figure object.
    """
    fig, ax = plt.subplots(figsize=(6, 1.2))

    # Draw the background bar (full 10)
    ax.barh(["Score"], [10], color="#ecf0f1", height=0.5, edgecolor="#bdc3c7")

    # Choose color based on score
    if score >= 8:
        bar_color = "#2ecc71"   # green
    elif score >= 6:
        bar_color = "#3498db"   # blue
    elif score >= 4:
        bar_color = "#f39c12"   # orange
    else:
        bar_color = "#e74c3c"   # red

    # Draw the actual score bar on top
    ax.barh(["Score"], [score], color=bar_color, height=0.5)

    # Add score label in the center
    ax.text(
        5, 0, f"{score} / 10",
        va="center", ha="center",
        fontsize=14, fontweight="bold", color="black"
    )

    ax.set_xlim(0, 10)
    ax.axis("off")
    plt.tight_layout()

    return fig


# ─────────────────────────────────────────────────────────────
# MAIN APP UI
# ─────────────────────────────────────────────────────────────

def main():
    # ── Title & Subtitle ──────────────────────────────────────
    st.title("📄 AI Resume Parser & Job Match Analyzer")
    st.markdown(
        "Upload a resume and compare it with a job description to get a match score."
    )
    st.divider()

    # ── Two-column layout for inputs ──────────────────────────
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.subheader("📁 Upload Resume")
        uploaded_file = st.file_uploader(
            "Upload your resume (PDF or TXT)",
            type=["pdf", "txt"],
            help="Supported formats: PDF, TXT",
        )

    with col2:
        st.subheader("📋 Job Description")
        job_description = st.text_area(
            "Paste the job description here",
            height=200,
            placeholder=(
                "Example:\n"
                "We are looking for a Python developer with experience in "
                "Django, REST APIs, SQL, and Git. Knowledge of Machine Learning "
                "and AWS is a plus."
            ),
        )

    st.divider()

    # ── Analyze Button ────────────────────────────────────────
    analyze_button = st.button(
        "🔍 Analyze Resume",
        type="primary",
        use_container_width=True,
    )

    # ── Run Analysis when button is clicked ───────────────────
    if analyze_button:

        # ── VALIDATION ────────────────────────────────────────
        if uploaded_file is None:
            st.error("⚠️ Please upload a resume file first.")
            return

        if not job_description.strip():
            st.error("⚠️ Please enter a job description.")
            return

        # ── STEP 1: Extract Resume Text ───────────────────────
        with st.spinner("Reading your resume..."):
            if uploaded_file.name.endswith(".pdf"):
                resume_text = extract_text_from_pdf(uploaded_file)
            else:
                resume_text = extract_text_from_txt(uploaded_file)

        if not resume_text.strip():
            st.error(
                "❌ Could not extract text from the uploaded file.\n\n"
                "This can happen with scanned/image-based PDFs. "
                "Please try a text-based PDF or a .txt file."
            )
            return

        # ── STEP 2: Extract Basic Information ─────────────────
        candidate_name  = extract_name(resume_text)
        candidate_email = extract_email(resume_text)
        candidate_phone = extract_phone(resume_text)

        # ── STEP 3: Preprocess Both Texts ─────────────────────
        cleaned_resume = preprocess_text(resume_text)
        cleaned_job    = preprocess_text(job_description)

        # ── STEP 4: Extract Skills ─────────────────────────────
        resume_skills = extract_skills(resume_text)
        job_skills    = extract_skills(job_description)

        # ── STEP 5: Match Skills ───────────────────────────────
        match_result   = match_skills(resume_skills, job_skills)
        matched_skills = match_result["matched_skills"]
        missing_skills = match_result["missing_skills"]

        # ── STEP 6: TF-IDF Cosine Similarity ──────────────────
        similarity = calculate_similarity(cleaned_resume, cleaned_job)

        # ── STEP 7: Final Score ────────────────────────────────
        final_score  = calculate_final_score(
            len(matched_skills),
            len(job_skills),
            similarity,
        )
        label, emoji, color = get_recommendation(final_score)

        # ─────────────────────────────────────────────────────
        # DISPLAY RESULTS
        # ─────────────────────────────────────────────────────
        st.success("✅ Analysis Complete!")
        st.divider()

        # ── Candidate Information ──────────────────────────────
        st.subheader("👤 Candidate Information")
        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.metric("Name", candidate_name)
        with info_col2:
            st.metric("Email", candidate_email)
        with info_col3:
            st.metric("Phone", candidate_phone)

        st.divider()

        # ── Skills Columns ─────────────────────────────────────
        skills_col1, skills_col2 = st.columns(2)

        with skills_col1:
            st.subheader("🧠 Skills Found in Resume")
            if resume_skills:
                for skill in resume_skills:
                    st.write(f"• {skill}")
            else:
                st.info("No recognized skills found in the resume.")

        with skills_col2:
            st.subheader("💼 Skills Required by Job")
            if job_skills:
                for skill in job_skills:
                    st.write(f"• {skill}")
            else:
                st.info(
                    "No recognized skills found in the job description.\n\n"
                    "The text similarity score will still be calculated."
                )

        st.divider()

        # ── Match Results ──────────────────────────────────────
        match_col1, match_col2 = st.columns(2)

        with match_col1:
            st.subheader("✅ Matching Skills")
            if matched_skills:
                for skill in matched_skills:
                    st.success(f"✔ {skill}")
            else:
                st.warning("No skills matched between the resume and job description.")

        with match_col2:
            st.subheader("❌ Missing Skills")
            if missing_skills:
                for skill in missing_skills:
                    st.error(f"✘ {skill}")
            else:
                if job_skills:
                    st.success("🎉 No missing skills! Resume covers all required skills.")
                else:
                    st.info("No job skills to compare against.")

        st.divider()

        # ── Score & Recommendation ─────────────────────────────
        score_col1, score_col2 = st.columns([1, 1])

        with score_col1:
            st.subheader("📊 Resume Match Score")

            # Score gauge chart
            gauge_fig = create_score_gauge(final_score)
            st.pyplot(gauge_fig)
            plt.close(gauge_fig)

            # Show score details
            st.markdown(
                f"**Skill Match:** {len(matched_skills)} / {len(job_skills)} skills"
                if job_skills else "**Skill Match:** N/A"
            )
            st.markdown(f"**Text Similarity:** {round(similarity * 100, 1)}%")

        with score_col2:
            st.subheader("🏷️ Recommendation")

            # Display recommendation with large font
            st.markdown(
                f"""
                <div style="
                    text-align: center;
                    padding: 30px;
                    border-radius: 12px;
                    background-color: {'#d5f5e3' if color == 'green' else '#d6eaf8' if color == 'blue' else '#fef9e7' if color == 'orange' else '#fadbd8'};
                    border: 2px solid {'#2ecc71' if color == 'green' else '#3498db' if color == 'blue' else '#f39c12' if color == 'orange' else '#e74c3c'};
                ">
                    <p style="font-size: 48px; margin: 0;">{emoji}</p>
                    <p style="font-size: 28px; font-weight: bold; margin: 8px 0;">{label}</p>
                    <p style="font-size: 42px; font-weight: bold; margin: 0; color: {'#27ae60' if color == 'green' else '#2980b9' if color == 'blue' else '#e67e22' if color == 'orange' else '#c0392b'};">
                        {final_score} / 10
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # ── Bar Chart: Matched vs Missing ──────────────────────
        if job_skills:
            st.subheader("📈 Skills Match Overview")
            chart_fig = create_skills_chart(len(matched_skills), len(missing_skills))
            st.pyplot(chart_fig)
            plt.close(chart_fig)
        else:
            st.info("ℹ️ Bar chart not shown because no skills were identified in the job description.")

        st.divider()

        # ── How the Score Was Calculated ──────────────────────
        with st.expander("🔍 How was this score calculated?"):
            st.markdown(
                f"""
**Formula:**
```
skill_score  = matched_skills / total_job_skills = {len(matched_skills)} / {max(len(job_skills), 1)} = {round(len(matched_skills) / max(len(job_skills), 1), 3)}
similarity   = TF-IDF Cosine Similarity = {round(similarity, 3)}

final_score  = (skill_score × 7) + (similarity × 3)
             = ({round(len(matched_skills) / max(len(job_skills), 1), 3)} × 7) + ({round(similarity, 3)} × 3)
             = {round((len(matched_skills) / max(len(job_skills), 1)) * 7, 3)} + {round(similarity * 3, 3)}
             = {final_score} / 10
```
**Why this formula?**
- **70% weight on skills** — explicit skill matching is the most direct signal of job fit.
- **30% weight on text similarity** — captures experience descriptions, domain knowledge, and context that skills alone miss.
                """
            )


# ─────────────────────────────────────────────────────────────
# SIDEBAR: About the App
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("ℹ️ About")
    st.markdown(
        """
**AI Resume Parser & Job Match Analyzer**

A beginner-friendly NLP project that:
- Extracts text from PDF resumes
- Identifies skills using a predefined list
- Compares resume against job descriptions
- Calculates a match score using TF-IDF

---
**Tech Stack:**
- 🐍 Python 3.10+
- 📊 Streamlit
- 🔤 NLTK
- 🤖 Scikit-learn
- 📄 PyPDF2
- 📈 Matplotlib

---
**Score Guide:**
| Score | Label |
|-------|-------|
| 8–10 | ✅ Strong Match |
| 6–8  | 👍 Good Match |
| 4–6  | ⚠️ Average Match |
| 0–4  | ❌ Poor Match |
        """
    )
    st.divider()
    st.markdown("Built for learning & interview prep 🎓")


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
