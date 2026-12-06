# skills.py
# This file contains a predefined list of common tech skills
# and a function to extract those skills from any given text.

# ─────────────────────────────────────────────────────────────
# PREDEFINED SKILLS LIST
# We keep a simple list of skills that we know to look for.
# This is the easiest approach for a beginner project.
# ─────────────────────────────────────────────────────────────
SKILLS_LIST = [
    # Programming Languages
    "Python", "Java", "C++", "C", "C#", "JavaScript", "TypeScript",
    "Ruby", "Go", "Rust", "Swift", "Kotlin", "PHP", "Scala", "R",
    "MATLAB", "Perl", "Shell", "Bash",

    # Web Frontend
    "HTML", "CSS", "React", "Angular", "Vue.js", "Bootstrap",
    "Tailwind CSS", "jQuery", "Next.js", "Gatsby",

    # Web Backend
    "Node.js", "Django", "Flask", "FastAPI", "Spring Boot",
    "Express.js", "Laravel", "Ruby on Rails",

    # Databases
    "SQL", "MySQL", "PostgreSQL", "SQLite", "MongoDB", "Redis",
    "Cassandra", "Oracle", "Firebase",

    # Cloud & DevOps
    "AWS", "Azure", "Google Cloud", "Docker", "Kubernetes",
    "Jenkins", "CI/CD", "Terraform", "Ansible", "Linux",

    # Data Science & ML
    "Machine Learning", "Deep Learning", "NLP", "Computer Vision",
    "TensorFlow", "PyTorch", "Keras", "Scikit-learn",
    "Pandas", "NumPy", "Matplotlib", "Seaborn", "Tableau",
    "Power BI", "Data Analysis", "Statistics",

    # Version Control & Tools
    "Git", "GitHub", "GitLab", "Bitbucket", "JIRA", "Confluence",
    "Postman", "VS Code",

    # Other Common Skills
    "REST API", "GraphQL", "Microservices", "Agile", "Scrum",
    "OOP", "Data Structures", "Algorithms", "Unit Testing",
]

# ─────────────────────────────────────────────────────────────
# SKILL ALIASES (Normalization)
# Sometimes people write "js" instead of "JavaScript", etc.
# This dictionary maps common short forms to the full name.
# ─────────────────────────────────────────────────────────────
SKILL_ALIASES = {
    "js": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "ml": "Machine Learning",
    "dl": "Deep Learning",
    "ai": "Machine Learning",
    "mysql": "MySQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "mongo": "MongoDB",
    "sk-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "scikit learn": "Scikit-learn",
    "tf": "TensorFlow",
    "gcp": "Google Cloud",
    "k8s": "Kubernetes",
    "node": "Node.js",
    "nodejs": "Node.js",
    "reactjs": "React",
    "react.js": "React",
    "vuejs": "Vue.js",
    "angularjs": "Angular",
    "scss": "CSS",
    "sass": "CSS",
    "oop": "OOP",
    "dsa": "Data Structures",
    "rest": "REST API",
    "restful": "REST API",
    "api": "REST API",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "git hub": "GitHub",
    "git lab": "GitLab",
    "ci cd": "CI/CD",
    "cicd": "CI/CD",
    "agile scrum": "Agile",
}


def extract_skills(text):
    """
    Extract skills from the given text.

    How it works:
    1. Convert everything to lowercase for easier matching.
    2. First check if any alias matches (e.g., "js" → "JavaScript").
    3. Then check if any full skill name appears in the text.
    4. Return a sorted list of unique matched skills.

    Args:
        text (str): The text to search (resume or job description).

    Returns:
        list: A list of skill names found in the text.
    """
    if not text:
        return []

    # Lowercase the text so matching is case-insensitive
    text_lower = text.lower()

    found_skills = set()  # Use a set to avoid duplicates

    # Step 1: Check aliases first
    # e.g., if "js" appears in the text, add "JavaScript"
    for alias, canonical_skill in SKILL_ALIASES.items():
        # We look for the alias as a word (surrounded by non-alphanumeric chars)
        # This prevents "c" matching inside "science"
        import re
        # \b is a word boundary in regex
        pattern = r'\b' + re.escape(alias) + r'\b'
        if re.search(pattern, text_lower):
            found_skills.add(canonical_skill)

    # Step 2: Check each skill in our predefined list
    for skill in SKILLS_LIST:
        # Check if the skill name (lowercased) appears in the text
        if skill.lower() in text_lower:
            found_skills.add(skill)

    # Return a sorted list for consistent display
    return sorted(list(found_skills))
