# 🎓 Student Feedback Analyzer

A web app that reads student feedback and finds the sentiment for each topic
(teaching, facilities, canteen, transportation, library) instead of just one score for the whole text.

**Example**

> "The teaching quality is excellent, but the college bus service needs improvement."

| Topic | Sentiment |
|---|---|
| Teaching quality | Positive |
| Transportation | Negative |
| **Overall** | **Mixed** |

## Tech stack
- Python
- Streamlit (web UI + dashboard)
- SQLite / SQL (stores feedback)
- VADER (sentiment analysis)

## How it works
1. Feedback is split into clauses (at "but", commas, full stops).
2. Each clause is matched to a category using keywords.
3. VADER scores each clause; some negative phrases (e.g. "needs improvement") are handled explicitly.
4. Results are saved in SQLite and shown on the dashboard.

## Run locally
```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
streamlit run app.py
```

## Limitations and future work
- Keyword-based topic detection; can miss unusual wording.
- Planned: swap VADER for Google Cloud Natural Language API (entity sentiment).
- Planned: export reports, login for admins.

## Screenshots
### Submit feedback
![Submit feedback](submit.png)

### Dashboard
![Dashboard](dashboard.png)
