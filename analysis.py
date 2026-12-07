"""Statistics and persona model for the App Survey dashboard (no Streamlit code).

Personas
--------
Each respondent gets 9 behaviour scores (how often they go out, how hard they
find discovery, group friction, budget sensitivity, need for proof, appetite for
group tools, explorer streak, active fun, social-media discovery). The scores are
standardised and each person is assigned to the nearest of 4 persona centroids.
The centroids come from k-means (k=4, 100 restarts) fitted on the 111 responses
collected by 6 Dec 2026 and are stored in persona_model.json, so persona names
stay stable while new responses are assigned automatically.

Fit quality (at fit time): silhouette 0.13, per-persona bootstrap Jaccard
0.55–0.66, so the personas are directional, not hard segments.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact

from survey_data import AGREE_ORDER, MULTI, QUESTION_LABELS, YES, short

MODEL_FILE = Path(__file__).parent / "persona_model.json"

FREQ_SCORE = {"Almost every day": 5, "3–4 times a week": 4, "1–2 times a week": 3,
              "A few times a month": 2, "Once a month or less": 1, "Rarely": 0}
AGREE_SCORE = {v: i for i, v in enumerate(AGREE_ORDER)}

DIMENSION_LABELS = {
    "social_out": "Goes out often",
    "discovery_pain": "Finds discovery hard",
    "group_friction": "Group friction",
    "budget": "Budget-sensitive",
    "trust_proof": "Needs proof it's worth it",
    "group_tools": "Wants group/social tools",
    "explorer": "Explorer streak",
    "active_fun": "Into active fun",
    "social_media": "Discovers via social media",
}

# Persona metadata. Keys are the centroid index in persona_model.json.
# Descriptions were written from the profiles at fit time; numbers on the page are live.
PERSONAS = {
    3: dict(
        name="The Scroll-and-Go Socialite", emoji="📱", color="#2a78d6",
        tagline="Finds every plan on Instagram or TikTok, then goes out with friends.",
        story=("Goes out often, usually with friends, and every new place starts on social media. "
               "What annoys them is that the information is spread across apps and there aren't "
               "enough real photos or videos to know what a place is like."),
        win=["One feed that pulls everything together", "Real visitor photos & videos",
             "Vibe/mood filters that feel like scrolling"],
    ),
    1: dict(
        name="The Group Negotiator", emoji="🤝", color="#eb6834",
        tagline="Asks friends, sticks to known places, and spends ages agreeing on a plan.",
        story=("Rarely uses social media to find places. They ask friends or go back to familiar "
               "spots instead. Group planning is the pain point: everyone wants something "
               "different and it's hard to find an activity everyone enjoys. They care about budget, too."),
        win=["Budget filters that work for the whole group", "Fresh ideas beyond friends' usual suggestions",
             "Low-effort decisions: they argue most but don't ask for heavy social features"],
    ),
    0: dict(
        name="The Hidden-Gem Explorer", emoji="🧭", color="#1baf7a",
        tagline="Hunts for hidden gems, outdoor spots and pop-ups, on a budget.",
        story=("Loves exploring new places, the outdoors and events, and finds them on social media. "
               "Wants proof a place is worth it before going, needs to keep costs down, and is the "
               "most open to social features and to temporary events and pop-ups."),
        win=["Pop-ups & temporary events nearby", "Proof: photos, videos and reviews",
             "Budget filter + wishlist to save finds"],
    ),
    2: dict(
        name="The Easy-Going Regular", emoji="😌", color="#eda100",
        tagline="Already knows where to go, and rarely argues about it.",
        story=("Goes out often and finds discovery easy, so it isn't really a problem for them. "
               "There's little group friction and few frustrations. They're the least convinced "
               "they need an app and will need a reason to switch from their routine."),
        win=["‘Trending near me’ to beat the routine", "Zero-effort, location-first suggestions",
             "Quick wins, no setup"],
    ),
}
PERSONA_ORDER = [3, 1, 0, 2]  # display order (also the colour order)


# ---------------------------------------------------------------------------
# Personas
# ---------------------------------------------------------------------------
def _has(df, col, options):
    return df[col].map(lambda lst: sum(o in lst for o in options)).astype(float)


def persona_scores(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "social_out": df["freq"].map(FREQ_SCORE).fillna(2.5),
        "discovery_pain": df["difficulty"].fillna(3).astype(float),
        "group_friction": df["agree"].map(AGREE_SCORE).fillna(2) + 0.5 * _has(df, "challenges", [
            "Everyone wants to do something different", "Too many suggestions and no final decision",
            "Finding an activity everyone enjoys", "Someone usually ends up compromising"]),
        "budget": _has(df, "frustrations", ["Difficult to find activities within my budget",
                                            "Prices are unavailable or inaccurate"])
        + _has(df, "challenges", ["Finding somewhere that fits everyone's budget"])
        + _has(df, "features", ["Filter by budget and price range"]),
        "trust_proof": _has(df, "frustrations", ["Hard to know whether a place is actually worth visiting",
                                                 "Not enough photos or videos to understand the experience"])
        + _has(df, "features", ["See photos and videos from actual visitors",
                                "Read reviews and recommendations from other users"]),
        "group_tools": _has(df, "features", [
            "Create group plans and vote on activities with friends",
            "Receive recommendations based on the combined preferences of my group",
            "Create group outings and invite friends", "See places my friends have visited or saved",
            "Follow friends and other users with similar interests"]),
        "explorer": _has(df, "activities", ["Exploring new places and hidden gems", "Events, concerts and festivals",
                                            "Cultural activities (museums, exhibitions, etc.)",
                                            "Workshops and creative activities"])
        + _has(df, "features", ["Discover temporary events, pop-ups and activities happening nearby",
                                "See which places are trending among people in my city"]),
        "active_fun": _has(df, "activities", ["Sports (padel, football, bowling, etc.)",
                                              "Entertainment (cinema, gaming, escape rooms, etc.)",
                                              "Outdoor activities and parks"]),
        "social_media": (df["discovery"] == "Search Instagram or TikTok").astype(float),
    }, index=df.index)


def assign_personas(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Return (persona id per respondent, standardised scores)."""
    model = json.loads(MODEL_FILE.read_text())
    raw = persona_scores(df)[model["features"]]
    z = (raw - np.array(model["mean"])) / np.array(model["std"])
    cent = np.array(model["centroids"])
    dist = np.linalg.norm(z.values[:, None, :] - cent[None, :, :], axis=2)
    return pd.Series(dist.argmin(axis=1), index=df.index, name="persona"), z


def persona_name(pid) -> str:
    p = PERSONAS[int(pid)]
    return f"{p['emoji']} {p['name']}"


def whole_percents(counts) -> list[int]:
    """Round shares to whole percents that always add up to 100 (largest-remainder method)."""
    counts = np.asarray(counts, dtype=float)
    if counts.sum() == 0:
        return [0] * len(counts)
    exact = counts / counts.sum() * 100
    out = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - out), kind="stable")[: 100 - out.sum()]:
        out[i] += 1
    return out.tolist()


# ---------------------------------------------------------------------------
# Indicators (one yes/no column per answer option)
# ---------------------------------------------------------------------------
def indicators(df: pd.DataFrame, min_count: int = 8) -> tuple[pd.DataFrame, dict]:
    """Binary matrix of every answer option. Returns (matrix, {col: (question, option)})."""
    cols, meta = {}, {}

    def add(q, opt, mask):
        key = f"{q}|{opt}"
        cols[key], meta[key] = mask.astype(bool), (q, opt)

    for q in ["age", "gender", "freq", "company", "discovery", "agree", "intent"]:
        for v in df[q].unique():
            if v == "No answer":
                continue
            add(q, v, df[q] == v)
    add("difficulty", "finds it hard (4–5)", df["difficulty"] >= 4)
    add("difficulty", "finds it easy (1–2)", df["difficulty"] <= 2)
    add("agree", "struggles often (frequently/very)", df["agree"].isin(["Frequently", "Very frequently"]))
    add("freq", "goes out 3+ times a week", df["freq"].isin(["Almost every day", "3–4 times a week"]))
    add("intent", "would download (definitely/probably)", df["intent"].isin(YES))
    for q in MULTI:
        for v in df[q].explode().dropna().unique():
            if v == "Other":
                continue
            add(q, v, df[q].map(lambda lst, v=v: v in lst))
    if "persona" in df:
        for pid in df["persona"].unique():
            add("persona", persona_name(pid), df["persona"] == pid)
    m = pd.DataFrame(cols, index=df.index)
    keep = m.sum().between(min_count, len(m) - min_count)
    m = m.loc[:, keep]
    return m, {k: meta[k] for k in m.columns}


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def option_links(df: pd.DataFrame, min_count: int = 8) -> pd.DataFrame:
    """Fisher exact test for every pair of answer options from different questions.

    For A -> B: share choosing B among those who chose A vs among those who didn't.
    q = Benjamini–Hochberg false-discovery-rate adjusted p-value.
    """
    m, meta = indicators(df, min_count)
    rows = []
    for a, b in itertools.combinations(m.columns, 2):
        qa, qb = meta[a][0], meta[b][0]
        if qa == qb or {qa, qb} & {"persona"}:
            continue
        x, y = m[a].values, m[b].values
        t = np.array([[np.sum(x & y), np.sum(x & ~y)], [np.sum(~x & y), np.sum(~x & ~y)]])
        _, p = fisher_exact(t)
        # orient so A is the smaller group (reads more naturally as "people who ...")
        if x.sum() > y.sum():
            a, b, x, y, qa, qb = b, a, y, x, qb, qa
        p_with, p_without = y[x].mean(), y[~x].mean()
        rows.append(dict(
            q_a=qa, opt_a=meta[a][1], q_b=qb, opt_b=meta[b][1],
            n_a=int(x.sum()), with_a=p_with, without_a=p_without,
            diff=p_with - p_without, lift=p_with / max(y.mean(), 1e-9), p=p,
        ))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q"] = bh_fdr(out["p"].values)
    return out.sort_values("p").reset_index(drop=True)


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float, int]:
    """Bias-corrected Cramér's V, chi-square p-value, n."""
    mask = (x.astype(str) != "No answer") & (y.astype(str) != "No answer") & x.notna() & y.notna()
    ct = pd.crosstab(x[mask], y[mask])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0, 1.0, int(mask.sum())
    chi2, p, _, _ = chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    denom = min(kc - 1, rc - 1)
    return (float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0), float(p), int(n)


def association_matrix(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    v = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    p = pd.DataFrame(np.zeros((len(cols), len(cols))), index=cols, columns=cols)
    for a, b in itertools.combinations(cols, 2):
        val, pv, _ = cramers_v(df[a].astype(str), df[b].astype(str))
        v.loc[a, b] = v.loc[b, a] = val
        p.loc[a, b] = p.loc[b, a] = pv
    return v, p


def rate_by(df: pd.DataFrame, mask_col: pd.Series, outcome: pd.Series) -> pd.DataFrame:
    g = pd.DataFrame({"g": mask_col, "y": outcome}).groupby("g")["y"]
    return pd.DataFrame({"rate": g.mean(), "n": g.size()})


def label(q: str, opt: str) -> str:
    return f"{QUESTION_LABELS.get(q, q)}: {short(opt)}"
