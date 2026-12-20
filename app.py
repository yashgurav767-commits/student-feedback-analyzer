"""
Student Feedback Analyzer
Python + Streamlit + SQLite + VADER (aspect-based sentiment)

Run:  streamlit run app.py
"""
import re
import sqlite3
from contextlib import closing
from datetime import datetime

import pandas as pd
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DB_FILE = "feedback.db"

# ---------- Categories and the keywords that identify them ----------
CATEGORIES = {
    "Teaching quality": ["teaching", "teacher", "teachers", "faculty", "professor",
                         "professors", "lecture", "lectures", "staff"],
    "College facilities": ["facilities", "facility", "classroom", "classrooms", "lab",
                           "labs", "wifi", "infrastructure", "campus", "washroom",
                           "washrooms", "ground"],
    "Canteen": ["canteen", "food", "cafeteria", "mess", "snacks", "lunch"],
    "Transportation": ["bus", "buses", "transport", "transportation", "shuttle"],
    "Library": ["library", "books", "librarian"],
}

# Phrases VADER can miss (e.g. "needs improvement" is really negative)
NEGATIVE_HINTS = [
    "needs improvement", "need improvement", "needs to improve", "not good",
    "too late", "crowded", "dirty", "overpriced", "too expensive", "poor",
    "not clean", "very bad", "worst", "not enough", "lacking", "unhygienic",
]

SAMPLES = [
    "The teaching quality is excellent, but the college bus service needs improvement.",
    "The library has a great collection of books and a peaceful environment.",
    "Canteen food is tasty but overpriced.",
    "The bus is always late and very crowded.",
    "Labs are well equipped and the faculty is very supportive.",
    "WiFi in the campus is poor, but classrooms are clean.",
]


@st.cache_resource
def get_analyzer():
    return SentimentIntensityAnalyzer()


def label(score: float) -> str:
    if score >= 0.2:
        return "Positive"
    if score <= -0.2:
        return "Negative"
    return "Neutral"


def score_clause(clause: str) -> float:
    score = get_analyzer().polarity_scores(clause)["compound"]
    lowered = clause.lower()
    if any(hint in lowered for hint in NEGATIVE_HINTS):
        score = min(score, -0.5)
    return score


def analyze(text: str):
    """Returns (aspects, overall). aspects = {category: (label, score)}"""
    clauses = re.split(
        r"[.!?;,]|\bbut\b|\bhowever\b|\balthough\b|\bwhereas\b",
        text,
        flags=re.IGNORECASE,
    )
    scores = {}
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        lowered = clause.lower()
        found = [
            cat for cat, words in CATEGORIES.items()
            if any(re.search(rf"\b{w}\b", lowered) for w in words)
        ]
        if found:
            s = score_clause(clause)
            for cat in found:
                scores.setdefault(cat, []).append(s)

    if not scores:  # no known category found -> judge the whole text
        scores["General"] = [score_clause(text)]

    aspects = {}
    for cat, vals in scores.items():
        avg = sum(vals) / len(vals)
        aspects[cat] = (label(avg), round(avg, 3))

    labels = [v[0] for v in aspects.values()]
    if "Positive" in labels and "Negative" in labels:
        overall = "Mixed"
    elif "Negative" in labels:
        overall = "Negative"
    elif "Positive" in labels:
        overall = "Positive"
    else:
        overall = "Neutral"
    return aspects, overall


# ---------- Database (SQLite) ----------
def init_db():
    with closing(sqlite3.connect(DB_FILE)) as conn, conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                overall TEXT NOT NULL,
                created_at TEXT NOT NULL)"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS aspects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                feedback_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                sentiment TEXT NOT NULL,
                score REAL NOT NULL,
                FOREIGN KEY (feedback_id) REFERENCES feedback(id))"""
        )


def save_feedback(text, aspects, overall):
    with closing(sqlite3.connect(DB_FILE)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO feedback (text, overall, created_at) VALUES (?, ?, ?)",
            (text, overall, datetime.now().strftime("%Y-%m-%d %H:%M")),
        )
        fid = cur.lastrowid
        for cat, (sent, score) in aspects.items():
            conn.execute(
                "INSERT INTO aspects (feedback_id, category, sentiment, score) "
                "VALUES (?, ?, ?, ?)",
                (fid, cat, sent, score),
            )


def read_sql(query: str) -> pd.DataFrame:
    with closing(sqlite3.connect(DB_FILE)) as conn:
        return pd.read_sql_query(query, conn)


def clear_all():
    with closing(sqlite3.connect(DB_FILE)) as conn, conn:
        conn.execute("DELETE FROM aspects")
        conn.execute("DELETE FROM feedback")


# ---------- UI ----------
ICON = {"Positive": "🟢", "Negative": "🔴", "Neutral": "⚪", "Mixed": "🟡"}

st.set_page_config(page_title="Student Feedback Analyzer", page_icon="🎓", layout="wide")
init_db()

st.title("🎓 Student Feedback Analyzer")
st.caption("Understands what students feel about teaching, facilities, canteen, transport and library.")

tab1, tab2, tab3 = st.tabs(["✍️ Submit feedback", "📊 Dashboard", "🗂️ All feedback"])

with tab1:
    text = st.text_area(
        "Write your feedback",
        height=130,
        placeholder="The teaching quality is excellent, but the college bus service needs improvement.",
    )
    if st.button("Analyze & Save", type="primary"):
        if not text.strip():
            st.warning("Please write some feedback first.")
        else:
            aspects, overall = analyze(text.strip())
            save_feedback(text.strip(), aspects, overall)
            st.success("Feedback analyzed and saved!")
            for cat, (sent, score) in aspects.items():
                st.write(f"{ICON[sent]} **{cat}**: {sent}  (score {score})")
            st.subheader(f"Overall feedback: {ICON[overall]} {overall}")

with tab2:
    if st.button("Load sample data"):
        for s in SAMPLES:
            a, o = analyze(s)
            save_feedback(s, a, o)
        st.rerun()

    total = read_sql("SELECT COUNT(*) AS n FROM feedback")["n"][0]
    if total == 0:
        st.info("No data yet. Submit feedback, or load sample data.")
    else:
        df = read_sql("SELECT category, sentiment FROM aspects")
        overall_df = read_sql("SELECT overall FROM feedback")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total feedback", int(total))
        pos_pct = (df["sentiment"] == "Positive").mean() * 100
        neg_pct = (df["sentiment"] == "Negative").mean() * 100
        c2.metric("Positive opinions", f"{pos_pct:.0f}%")
        c3.metric("Negative opinions", f"{neg_pct:.0f}%")

        st.subheader("Sentiment by category")
        counts = df.groupby(["category", "sentiment"]).size().unstack(fill_value=0)
        st.bar_chart(counts)

        st.subheader("Overall feedback split")
        st.bar_chart(overall_df["overall"].value_counts())

        if st.button("Delete all data"):
            clear_all()
            st.rerun()

with tab3:
    data = read_sql(
        """SELECT f.created_at AS time, f.text AS feedback, f.overall,
                  GROUP_CONCAT(a.category || ': ' || a.sentiment, ' | ') AS details
           FROM feedback f LEFT JOIN aspects a ON a.feedback_id = f.id
           GROUP BY f.id ORDER BY f.id DESC"""
    )
    if data.empty:
        st.info("Nothing saved yet.")
    else:
        st.dataframe(data, use_container_width=True)
