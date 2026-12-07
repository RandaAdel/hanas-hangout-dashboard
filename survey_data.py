"""Loading and cleaning the App Survey responses (no Streamlit code here)."""

import re

import gspread
import pandas as pd

SPREADSHEET_NAME = "App Survey"

COLUMN_PREFIXES = {
    "Submitted at": "submitted",
    "How old are you?": "age",
    "Gender": "gender",
    "How often do you go out?": "freq",
    "What do you typically enjoy": "activities",
    "Who do you usually go out with?": "company",
    "When you're planning an outing": "discovery",
    "How difficult is it": "difficulty",
    "What frustrates you most": "frustrations",
    "How often do you find it difficult to agree": "agree",
    "What are the biggest challenges": "challenges",
    "How likely would you be": "intent",
    "Which of the following features": "features",
    "Would you like to leave": "contact",
}
SINGLE = ["age", "gender", "freq", "company", "discovery", "agree", "intent"]
MULTI = ["activities", "frustrations", "challenges", "features"]

QUESTION_LABELS = {
    "age": "Age group",
    "gender": "Gender",
    "freq": "How often they go out",
    "company": "Who they go out with",
    "discovery": "How they find places",
    "difficulty": "Discovery difficulty",
    "agree": "Struggle to agree",
    "intent": "Download intent",
    "activities": "Activities",
    "frustrations": "Frustration",
    "challenges": "Group challenge",
    "features": "Wanted feature",
    "persona": "Persona",
}

AGE_ORDER = ["13–15", "16–18", "19–22", "23–25", "26+"]
FREQ_ORDER = [
    "Almost every day", "3–4 times a week", "1–2 times a week",
    "A few times a month", "Once a month or less", "Rarely",
]
AGREE_ORDER = ["Never", "Rarely", "Sometimes", "Frequently", "Very frequently"]
INTENT_ORDER = ["Definitely wouldn't", "Probably wouldn't", "Not sure", "Probably would", "Definitely would"]
YES = ["Definitely would", "Probably would"]

SHORT_LABELS = {
    "Receive recommendations based on the combined preferences of my group": "Group-based recommendations",
    "Receive personalized recommendations based on my interests": "Personalised recommendations",
    "Discover temporary events, pop-ups and activities happening nearby": "Temporary events & pop-ups nearby",
    "Create group plans and vote on activities with friends": "Group plans & voting",
    "See which places are trending among people in my city": "Trending places in my city",
    "Follow friends and other users with similar interests": "Follow friends & similar users",
    "Discover places and activities near my location": "Places & activities near me",
    "See photos and videos from actual visitors": "Visitor photos & videos",
    "Read reviews and recommendations from other users": "User reviews",
    "Agreeing on a location that is convenient for everyone": "Convenient location for all",
    "Finding somewhere that fits everyone's budget": "Fits everyone's budget",
    "Not enough photos or videos to understand the experience": "Not enough photos/videos",
    "Hard to know whether a place is actually worth visiting": "Is it actually worth it?",
    "Hard to find places that match my interests or mood": "Matching my interests or mood",
    "Information is scattered across different platforms": "Info scattered across platforms",
    "Different groups depending on the occasion": "Different groups",
    "Too many suggestions and no final decision": "Too many suggestions, no decision",
    "Everyone wants to do something different": "Everyone wants something different",
    "Difficult to find activities within my budget": "Hard to find things within budget",
    "Search Instagram or TikTok": "Instagram / TikTok",
    "Ask friends for suggestions": "Ask friends",
    "Visit places I already know": "Places I already know",
}


def short(label) -> str:
    label = str(label)
    if label in SHORT_LABELS:
        return SHORT_LABELS[label]
    return re.sub(r"\s*\(.*?\)", "", label).strip()


def split_multi(value) -> list[str]:
    """Split a multi-select cell on commas that are not inside parentheses.

    Option labels that themselves contain a comma (e.g. "Events, concerts and
    festivals") produce a fragment starting with a lowercase letter; those are
    glued back onto the previous option.
    """
    parts, depth, cur = [], 0, ""
    for ch in str(value or ""):
        depth += ch == "("
        depth -= ch == ")"
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    merged: list[str] = []
    for p in filter(None, parts):
        if merged and p[0].islower():
            merged[-1] = f"{merged[-1]}, {p}"
        else:
            merged.append(p)
    return merged


def fetch_raw(gc: gspread.Client) -> pd.DataFrame:
    return pd.DataFrame(gc.open(SPREADSHEET_NAME).sheet1.get_all_records())


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in raw.columns:
        for prefix, key in COLUMN_PREFIXES.items():
            if str(col).startswith(prefix):
                rename[col] = key
    df = raw.rename(columns=rename)
    missing = set(COLUMN_PREFIXES.values()) - set(df.columns)
    if missing:
        raise ValueError(f"Sheet is missing expected columns: {sorted(missing)}")

    # Privacy: keep only a yes/no flag for contact details, never the details.
    df["left_contact"] = df["contact"].astype(str).str.strip().ne("")
    df = df[[*COLUMN_PREFIXES.values(), "left_contact"]].drop(columns="contact")

    for c in SINGLE:
        df[c] = df[c].astype(str).str.strip().replace("", "No answer")
    df["age"] = df["age"].str.replace("-", "–", regex=False)
    df["gender"] = df["gender"].replace("No answer", "Not specified")
    df["difficulty"] = pd.to_numeric(df["difficulty"], errors="coerce")
    df["submitted"] = pd.to_datetime(df["submitted"], errors="coerce")
    for c in MULTI:
        df[c] = df[c].map(split_multi)
    return df.reset_index(drop=True)
