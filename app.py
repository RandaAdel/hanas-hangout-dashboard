"""App Survey dashboard — Streamlit.

Pulls live responses from the "App Survey" Google Sheet and shows aggregate
insights, relationships between answers, and data-driven personas. The
contact-details column is dropped on load and never shown.

Run locally:   streamlit run app.py
"""

from pathlib import Path

import gspread
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import fisher_exact

import analysis as an
from survey_data import (AGE_ORDER, AGREE_ORDER, FREQ_ORDER, INTENT_ORDER, MULTI, QUESTION_LABELS,
                         SPREADSHEET_NAME, YES, clean, fetch_raw, short)

CREDENTIALS_FILE = Path(__file__).parent / "credentials.json"

st.set_page_config(page_title="App Survey Insights", page_icon="📍", layout="wide")

# ---------------------------------------------------------------------------
# Colours (validated categorical order: blue, orange, aqua, yellow, ...)
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#6250d6", "#e34948"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
NEUTRAL = "#c9c8c3"
MUTED = "#9a9993"
SEQ_BLUE = ["#e4effc", "#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
ORD_BLUE_5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
DIV_5 = ["#e34948", "#f2a3a2", NEUTRAL, "#86b6ef", "#2a78d6"]  # red pole · gray mid · blue pole
DIV_SCALE = [[0, "#e34948"], [0.25, "#f2a3a2"], [0.5, "#f0efec"], [0.75, "#86b6ef"], [1, "#2a78d6"]]
INTENT_COLORS = dict(zip(INTENT_ORDER, DIV_5))
GRID = "rgba(128,128,128,.15)"

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 2rem;}
.hero {
  background: linear-gradient(120deg, #2a78d6 0%, #6250d6 55%, #e87ba4 100%);
  border-radius: 16px; padding: 28px 32px; color: #fff; margin-bottom: 1.2rem;
}
.hero h1 {color:#fff; margin:0 0 .25rem 0; font-size: 2.1rem;}
.hero p {color: rgba(255,255,255,.92); margin:0; font-size: 1.05rem;}
.kpi {border-radius: 14px; padding: 16px 18px; border: 1px solid rgba(128,128,128,.18);
      background: rgba(128,128,128,.04); height: 100%;}
.kpi .label {font-size: .82rem; opacity: .75; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {font-size: 2rem; font-weight: 700; line-height: 1.2; margin: 4px 0;}
.kpi .sub {font-size: .85rem; opacity: .7;}
.insight {border-radius: 14px; padding: 16px 18px; margin-bottom: 14px;}
.insight .tag {font-size:.75rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em;}
.insight .head {font-size: 1.12rem; font-weight: 700; margin: 4px 0;}
.insight .body {font-size: .93rem; opacity: .88;}
.badge {display:inline-block; font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:999px;
        background: rgba(128,128,128,.14); margin-top:8px;}
.persona {border-radius: 16px; padding: 20px 22px; margin-bottom: 16px; border: 1px solid rgba(128,128,128,.18);}
.persona .top {display:flex; align-items:center; gap:12px;}
.persona .emoji {font-size: 2.2rem;}
.persona .name {font-size: 1.25rem; font-weight: 800;}
.persona .share {font-size: .85rem; opacity: .75;}
.persona .tagline {font-style: italic; margin: 8px 0 6px 0;}
.persona .story {font-size: .92rem; opacity: .88;}
.persona .stats {display:flex; gap:10px; margin: 12px 0; flex-wrap: wrap;}
.persona .stat {flex:1; min-width: 90px; background: rgba(255,255,255,.55); border-radius: 10px; padding: 8px 10px;}
.persona .stat b {font-size: 1.1rem; display:block; white-space: nowrap;}
.persona .stat span {font-size: .75rem; opacity: .75;}
.persona h5 {margin: 10px 0 4px 0; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; opacity: .8;}
.persona ul {margin: 0 0 0 1.1rem; padding: 0; font-size: .9rem;}
</style>
""",
    unsafe_allow_html=True,
)


def tint(hex_color: str, alpha: float = 0.10) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i: i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def kpi(col, label, value, sub, accent):
    col.markdown(
        f'<div class="kpi" style="border-top:5px solid {accent}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def insight(col, tag, head, body, accent, badge: str = ""):
    badge_html = f'<div class="badge">{badge}</div>' if badge else ""
    col.markdown(
        f'<div class="insight" style="border-left:6px solid {accent};background:{tint(accent)}">'
        f'<div class="tag" style="color:{accent}">{tag}</div><div class="head">{head}</div>'
        f'<div class="body">{body}</div>{badge_html}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _has_secrets() -> bool:
    try:
        return "gcp_service_account" in st.secrets
    except Exception:  # no secrets.toml at all
        return False


CHECK_EVERY_SECONDS = 30  # how often open dashboards look for new responses


@st.cache_resource
def sheets_client() -> gspread.Client:
    if _has_secrets():
        return gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
    return gspread.service_account(filename=str(CREDENTIALS_FILE))


@st.cache_resource
def spreadsheet() -> gspread.Spreadsheet:
    return sheets_client().open(SPREADSHEET_NAME)


@st.cache_data(ttl=CHECK_EVERY_SECONDS // 2, show_spinner=False)
def sheet_version() -> str:
    """When the sheet was last modified. Changes whenever a response is added or edited."""
    try:
        return spreadsheet().get_lastUpdateTime()
    except gspread.SpreadsheetNotFound:
        raise
    except Exception:  # network/quota hiccup: keep showing current data
        return ""


@st.cache_data(ttl=600, show_spinner="Loading survey responses…")
def load_data(version: str) -> pd.DataFrame:  # version is part of the cache key
    df = clean(fetch_raw(sheets_client()))
    df["persona"], _ = an.assign_personas(df)
    return df


@st.cache_data(ttl=600, show_spinner="Testing every pair of answers…")
def links_for(version: str, index: tuple) -> pd.DataFrame:
    d = load_data(version).loc[list(index)]
    return an.option_links(d)


@st.cache_data(ttl=600)
def assoc_for(version: str, index: tuple, cols: tuple):
    d = load_data(version).loc[list(index)].copy()
    d["difficulty"] = d["difficulty"].astype("Int64").astype(str).replace("<NA>", "No answer")
    d["persona"] = d["persona"].map(an.persona_name)
    return an.association_matrix(d, list(cols))


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------
BASE_LAYOUT = dict(
    margin=dict(l=10, r=30, t=40, b=10),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(size=13), barcornerradius=4, hoverlabel=dict(font_size=13),
)


def show(fig: go.Figure, height: int | None = None):
    margin = fig.layout.margin.to_plotly_json() if fig.layout.margin else {}
    fig.update_layout(**BASE_LAYOUT)
    if margin:
        fig.update_layout(margin=margin)
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True, theme="streamlit", config={"displayModeBar": False})


def share_single(df, col, order=None) -> pd.DataFrame:
    s = df[col][df[col] != "No answer"]
    counts = s.value_counts()
    if order:
        counts = counts.reindex([o for o in order if o in counts.index] + [i for i in counts.index if i not in order])
    out = counts.rename("count").to_frame()
    out["pct"] = out["count"] / max(len(s), 1)
    return out


def share_multi(df, col, exclude=("Other",)) -> pd.DataFrame:
    exploded = df[col].explode().dropna()
    exploded = exploded[~exploded.isin(exclude)]
    counts = exploded.value_counts().rename("count").to_frame()
    counts["pct"] = counts["count"] / max(len(df), 1)
    return counts


def hbar(data, color, title, top=None, highlight=0, ranked=True):
    d = data.sort_values("count", ascending=False) if ranked else data
    if top:
        d = d.head(top)
    d = d.iloc[::-1]
    n = len(d)
    colors = [color if (not highlight or i >= n - highlight) else tint(color, 0.45) for i in range(n)]
    fig = go.Figure(go.Bar(
        x=d["pct"], y=[short(i) for i in d.index], orientation="h", marker_color=colors,
        text=[f"{p:.0%}" for p in d["pct"]], textposition="outside", cliponaxis=False,
        customdata=list(zip(d.index, d["count"])),
        hovertemplate="<b>%{customdata[0]}</b><br>%{x:.0%} · %{customdata[1]} people<extra></extra>",
    ))
    fig.update_layout(title=title, bargap=0.35, showlegend=False)
    fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    show(fig, height=max(240, 42 * n + 70))


def vbar(data, color, title):
    fig = go.Figure(go.Bar(
        x=list(data.index), y=data["pct"], marker_color=color,
        text=[f"{p:.0%}" for p in data["pct"]], textposition="outside", cliponaxis=False,
        customdata=data["count"], hovertemplate="<b>%{x}</b><br>%{y:.0%} · %{customdata} people<extra></extra>",
    ))
    fig.update_layout(title=title, bargap=0.4, showlegend=False)
    fig.update_yaxes(tickformat=".0%", showgrid=True, gridcolor=GRID, rangemode="tozero")
    fig.update_xaxes(type="category")
    show(fig, height=340)


def stacked_rows(rows: pd.Series, cats: pd.Series, cat_order, colors: dict, title="", row_order=None,
                 row_labels: dict | None = None, label_min=0.08, height=None):
    """100% stacked horizontal bars: one bar per row group, segments = categories."""
    mask = (rows.astype(str) != "No answer") & (cats.astype(str) != "No answer")
    ct = pd.crosstab(rows[mask], cats[mask])
    if row_order is not None:
        ct = ct.reindex([r for r in row_order if r in ct.index])
    ct = ct.reindex(columns=[c for c in cat_order if c in ct.columns])
    pct = ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    ylab = [f"{(row_labels or {}).get(r, short(r))}  (n={ct.loc[r].sum()})" for r in ct.index]
    fig = go.Figure()
    for c in ct.columns:
        fig.add_trace(go.Bar(
            y=ylab, x=pct[c], name=short(c), orientation="h", marker_color=colors[c],
            marker_line=dict(color="white", width=2),
            text=[f"{v:.0%}" if v >= label_min else "" for v in pct[c]], textposition="inside",
            insidetextanchor="middle", customdata=ct[c],
            hovertemplate=f"<b>%{{y}}</b><br>{short(c)}: %{{x:.0%}} · %{{customdata}} people<extra></extra>",
        ))
    fig.update_layout(title=title, barmode="stack", bargap=0.3,
                      legend=dict(orientation="h", yanchor="top", y=-0.04, x=0, traceorder="normal"))
    fig.update_xaxes(range=[0, 1], showgrid=False, showticklabels=False)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=height or (110 + 52 * len(ct) + 40))


def stacked_100(data, order, colors, title, label_min=0.06):
    fig = go.Figure()
    for cat in order:
        if cat not in data.index:
            continue
        p, c = data.loc[cat, "pct"], data.loc[cat, "count"]
        fig.add_trace(go.Bar(
            x=[p], y=[""], orientation="h", name=cat, marker_color=colors[cat],
            marker_line=dict(color="white", width=2),
            text=[f"{p:.0%}" if p >= label_min else ""], textposition="inside", insidetextanchor="middle",
            hovertemplate=f"<b>{cat}</b><br>{p:.0%} · {c} people<extra></extra>",
        ))
    fig.update_layout(title=title, barmode="stack", bargap=0.3,
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, traceorder="normal"))
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False)
    show(fig, height=200)


def dumbbell(rows: pd.DataFrame, title: str, with_name: str, without_name: str, color=BLUE):
    """rows: label, with_a, without_a, n_a, (optional) note. Two dots per row joined by a line."""
    rows = rows.iloc[::-1]
    fig = go.Figure()
    for _, r in rows.iterrows():
        fig.add_trace(go.Scatter(
            x=[r["without_a"], r["with_a"]], y=[r["label"]] * 2, mode="lines",
            line=dict(color="rgba(128,128,128,.45)", width=2), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=rows["without_a"], y=rows["label"], mode="markers", name=without_name,
        marker=dict(color=MUTED, size=11, line=dict(color="white", width=2)),
        customdata=rows[["n_without"]] if "n_without" in rows else None,
        hovertemplate="%{y}<br>" + without_name + ": <b>%{x:.0%}</b><extra></extra>"))
    fig.add_trace(go.Scatter(
        x=rows["with_a"], y=rows["label"], mode="markers+text", name=with_name,
        marker=dict(color=color, size=13, line=dict(color="white", width=2)),
        text=[f"{v:.0%}" for v in rows["with_a"]], textposition="middle right", cliponaxis=False,
        customdata=np.stack([rows["n_a"], rows.get("note", pd.Series([""] * len(rows), index=rows.index))], axis=1),
        hovertemplate="%{y}<br>" + with_name + ": <b>%{x:.0%}</b> (n=%{customdata[0]})<br>%{customdata[1]}<extra></extra>"))
    fig.update_layout(title=title, legend=dict(orientation="h", yanchor="top", y=-0.06, x=0), hovermode="closest",
                      margin=dict(l=10, r=30, t=50, b=40))
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1.08], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    show(fig, height=110 + 46 * len(rows))


def evidence_badge(q: float | None, p: float | None = None) -> str:
    if q is not None and not np.isnan(q):
        if q < 0.10:
            return f"✅ Strong evidence · q = {q:.2f}"
        if q < 0.25:
            return f"🟡 Moderate evidence · q = {q:.2f}"
        return f"⚪ Directional only · q = {q:.2f}"
    if p is not None:
        return f"p = {p:.3f}"
    return ""


def lookup_q(links: pd.DataFrame, qa, oa, qb, ob) -> float:
    if links.empty:
        return float("nan")
    m = (((links.q_a == qa) & (links.opt_a == oa) & (links.q_b == qb) & (links.opt_b == ob))
         | ((links.q_a == qb) & (links.opt_a == ob) & (links.q_b == qa) & (links.opt_b == oa)))
    return float(links.loc[m, "q"].iloc[0]) if m.any() else float("nan")


def rate(mask_a: pd.Series, mask_b: pd.Series):
    """Share with B among A vs among not-A, plus Fisher p."""
    a, b = mask_a.astype(bool).values, mask_b.astype(bool).values
    if a.sum() == 0 or (~a).sum() == 0:
        return np.nan, np.nan, int(a.sum()), np.nan
    t = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
    return b[a].mean(), b[~a].mean(), int(a.sum()), fisher_exact(t)[1]


def has(df, col, option) -> pd.Series:
    return df[col].map(lambda lst: option in lst)


# ---------------------------------------------------------------------------
# Load + sidebar filters
# ---------------------------------------------------------------------------
try:
    VERSION = sheet_version()
    data = load_data(VERSION)
except gspread.SpreadsheetNotFound:
    st.error(f"Couldn't open the '{SPREADSHEET_NAME}' sheet. Share it with the service account email (Viewer).")
    st.stop()


@st.fragment(run_every=CHECK_EVERY_SECONDS)
def watch_for_new_responses(loaded_version: str):
    """Runs quietly in the background; reloads the whole page when the sheet changes."""
    latest = sheet_version()
    if latest and latest != loaded_version:
        st.rerun()
    st.caption(f"🟢 Live: {len(data)} responses. Checks for new ones every {CHECK_EVERY_SECONDS}s.")

PERSONA_LABELS = {pid: an.persona_name(pid) for pid in an.PERSONA_ORDER}
PERSONA_COLORS = {pid: an.PERSONAS[pid]["color"] for pid in an.PERSONA_ORDER}

with st.sidebar:
    st.header("🎛️ Filters")
    st.caption("Filters apply to every tab.")
    ages = st.multiselect("Age group", [a for a in AGE_ORDER if a in set(data["age"])], placeholder="All ages")
    genders = st.multiselect("Gender", sorted(data["gender"].unique()), placeholder="All genders")
    freqs = st.multiselect("Goes out…", [f for f in FREQ_ORDER if f in set(data["freq"])], placeholder="Any frequency")
    personas = st.multiselect("Persona", an.PERSONA_ORDER, format_func=PERSONA_LABELS.get, placeholder="All personas")
    st.divider()
    watch_for_new_responses(VERSION)
    if st.button("🔄 Refresh data"):
        sheet_version.clear()
        load_data.clear()
        links_for.clear()
        assoc_for.clear()
        st.rerun()

df = data.copy()
if ages:
    df = df[df["age"].isin(ages)]
if genders:
    df = df[df["gender"].isin(genders)]
if freqs:
    df = df[df["freq"].isin(freqs)]
if personas:
    df = df[df["persona"].isin(personas)]

N, N_ALL = len(df), len(data)
IDX = tuple(df.index)

st.markdown(
    f"""<div class="hero"><h1>📍 Where should we go?</h1>
<p>What {N_ALL} people told us about going out, finding new places and planning with friends:
how the answers connect, and the four kinds of people behind them.
{"" if N == N_ALL else f"<br><b>Filtered view: {N} respondents.</b>"}</p></div>""",
    unsafe_allow_html=True,
)
if N == 0:
    st.warning("No responses match these filters. Try removing one.")
    st.stop()
if N < 15:
    st.info(f"Only {N} respondents match these filters, so treat percentages and tests with caution.")

# ---------------------------------------------------------------------------
# Shared metrics
# ---------------------------------------------------------------------------
intent = share_single(df, "intent", INTENT_ORDER)
n_intent = int(intent["count"].sum())
pct_def = intent["pct"].get("Definitely would", 0)
pct_yes = pct_def + intent["pct"].get("Probably would", 0)
agree_tbl = share_single(df, "agree", AGREE_ORDER)
pct_struggle = agree_tbl["pct"].reindex(["Sometimes", "Frequently", "Very frequently"]).fillna(0).sum()
diff = df["difficulty"].dropna()
avg_diff = diff.mean() if len(diff) else float("nan")
pct_hard = (diff >= 4).mean() if len(diff) else 0
pct_easy = (diff <= 2).mean() if len(diff) else 0
disc = share_single(df, "discovery")
frus = share_multi(df, "frustrations", exclude=("Other", "I don't experience any particular frustration"))
chal = share_multi(df, "challenges", exclude=("Other", "We generally don't have difficulty deciding"))
feat = share_multi(df, "features")
acts = share_multi(df, "activities")
n_contact = int(df["left_contact"].sum())
yes_mask = df["intent"].isin(YES)
def_mask = df["intent"] == "Definitely would"
answered_intent = df["intent"] != "No answer"
links = links_for(VERSION, IDX)

tabs = st.tabs(["✨ Highlights", "🧑‍🤝‍🧑 Personas", "🔗 Relationships", "👥 Who answered",
                "🗺️ Going out", "😤 Pain points", "📱 The app", "🔍 Explore"])

# ===========================================================================
# Highlights
# ===========================================================================
with tabs[0]:
    c = st.columns(5)
    kpi(c[0], "Responses", f"{N}", f"of {N_ALL} total" if N != N_ALL else "survey respondents", VIOLET)
    kpi(c[1], "Would download", f"{pct_yes:.0%}", f"{pct_def:.0%} say <b>definitely</b>", BLUE)
    kpi(c[2], "Struggle to agree", f"{pct_struggle:.0%}", "at least sometimes, with friends", ORANGE)
    kpi(c[3], "Discovery difficulty", f"{avg_diff:.1f}<span style='font-size:1rem'>/5</span>",
        f"{pct_hard:.0%} rate it hard (4–5)", RED)
    kpi(c[4], "Early testers", f"{n_contact}", f"{n_contact / N:.0%} left contact details", AQUA)

    st.write("")
    st.subheader("What the data reveals")
    st.caption("Each finding compares two groups of respondents. The badge shows how strong the statistical "
               "evidence is after correcting for testing thousands of answer pairs (see the Relationships tab).")

    sub = df[answered_intent]
    hard, easy = sub["difficulty"] >= 4, sub["difficulty"] <= 2
    y_hard = sub.loc[hard, "intent"].isin(YES).mean() if hard.any() else np.nan
    y_easy = sub.loc[easy, "intent"].isin(YES).mean() if easy.any() else np.nan
    often = sub["agree"].isin(["Frequently", "Very frequently"])
    rarely = sub["agree"].isin(["Never", "Rarely"])
    y_often = sub.loc[often, "intent"].isin(YES).mean() if often.any() else np.nan
    y_rarely = sub.loc[rarely, "intent"].isin(YES).mean() if rarely.any() else np.nan

    ig = df["discovery"] == "Search Instagram or TikTok"
    fem, male = df["gender"] == "Female", df["gender"] == "Male"
    w_ig, m_ig = (ig[fem].mean() if fem.any() else np.nan), (ig[male].mean() if male.any() else np.nan)
    m_known = (df.loc[male, "discovery"].isin(["Visit places I already know", "Ask friends for suggestions"]).mean()
               if male.any() else np.nan)
    w_known = (df.loc[fem, "discovery"].isin(["Visit places I already know", "Ask friends for suggestions"]).mean()
               if fem.any() else np.nan)

    indecisive = has(df, "challenges", "Too many suggestions and no final decision")
    voting = has(df, "features", "Create group plans and vote on activities with friends")
    v_with, v_without, n_ind, _ = rate(indecisive, voting)

    photos = has(df, "frustrations", "Not enough photos or videos to understand the experience")
    repetitive = has(df, "frustrations", "Recommendations are repetitive")
    ph_ig, ph_other, _, _ = rate(ig, photos)
    rep_ig, rep_other, _, _ = rate(ig, repetitive)

    bud_self = has(df, "frustrations", "Difficult to find activities within my budget")
    bud_group = has(df, "challenges", "Finding somewhere that fits everyone's budget")
    b_with, b_without, _, _ = rate(bud_self, bud_group)

    loc_conv = has(df, "challenges", "Agreeing on a location that is convenient for everyone")
    popups = has(df, "features", "Discover temporary events, pop-ups and activities happening nearby")
    pu_with, pu_without, _, _ = rate(loc_conv, popups)

    vote_rank = (list(feat.index).index("Create group plans and vote on activities with friends") + 1
                 if "Create group plans and vote on activities with friends" in feat.index else "–")
    fmt = lambda v: "–" if pd.isna(v) else f"{v:.0%}"
    left, right = st.columns(2)
    insight(left, "Pain drives demand",
            f"The harder discovery feels, the more people want the app: {fmt(y_hard)} vs {fmt(y_easy)}",
            f"Of people who rate finding new places as hard (4–5), {fmt(y_hard)} would download the app. "
            f"Of those who find it easy (1–2), only {fmt(y_easy)} would. Most of the “not sure” answers come "
            f"from the easy group. <b>The people with the problem are the market.</b>",
            BLUE, evidence_badge(lookup_q(links, "difficulty", "finds it easy (1–2)", "intent", "Not sure")))
    insight(right, "Friction drives demand too",
            f"People who often argue over plans: {fmt(y_often)} would download, vs {fmt(y_rarely)} of those who rarely do",
            "Group indecision is a second, separate reason to want the app. Friction isn't linked to "
            "finding places hard (see the Relationships tab), so these are <b>two different needs</b>.",
            ORANGE, evidence_badge(lookup_q(links, "agree", "Rarely", "intent", "Not sure")))
    insight(left, "A gender split in discovery",
            f"{fmt(w_ig)} of women start on Instagram/TikTok, compared with {fmt(m_ig)} of men",
            f"Men rely on their own network instead: {fmt(m_known)} ask friends or go back to places they know, "
            f"compared with {fmt(w_known)} of women. Marketing through social content would reach mostly women. "
            f"Referrals are the way to reach men.",
            MAGENTA, evidence_badge(lookup_q(links, "gender", "Female", "discovery", "Search Instagram or TikTok")))
    insight(right, "Indecision → voting",
            f"People stuck on “too many suggestions” want group voting {fmt(v_with)} vs {fmt(v_without)}",
            f"Overall, group voting ranks only #{vote_rank} among features. But among the {n_ind} people whose plans stall "
            f"without a decision, it's {v_with / v_without if v_without else float('nan'):.1f}× as popular. "
            f"It's a niche feature, but it matters a lot to the people who need it.",
            VIOLET, evidence_badge(lookup_q(links, "features", "Create group plans and vote on activities with friends",
                                            "challenges", "Too many suggestions and no final decision")))
    insight(left, "Social feeds lack depth",
            f"Instagram/TikTok users complain about too few photos/videos ({fmt(ph_ig)} vs {fmt(ph_other)})",
            f"…but they almost never call recommendations repetitive ({fmt(rep_ig)} vs {fmt(rep_other)} of everyone "
            f"else). Social feeds give <b>variety but not depth</b>: people discover a place there but can't "
            f"tell what it's like. Visitor photos and videos fill that gap.",
            AQUA, evidence_badge(lookup_q(links, "frustrations", "Not enough photos or videos to understand the experience",
                                          "discovery", "Search Instagram or TikTok")))
    insight(right, "Budget pain follows people into groups",
            f"Those who struggle to find affordable things alone also struggle in groups ({fmt(b_with)} vs {fmt(b_without)})",
            f"And people who struggle to agree on a convenient location are far more interested in nearby "
            f"pop-ups and events ({fmt(pu_with)} vs {fmt(pu_without)}). A budget filter that works for the whole "
            f"group would solve both problems at once.",
            YELLOW, evidence_badge(lookup_q(links, "frustrations", "Difficult to find activities within my budget",
                                            "challenges", "Finding somewhere that fits everyone's budget")))

    st.markdown("##### Meet the four personas")
    pc = st.columns(4)
    all_pcts = dict(zip(an.PERSONA_ORDER, an.whole_percents([(data["persona"] == p).sum() for p in an.PERSONA_ORDER])))
    for col, pid in zip(pc, an.PERSONA_ORDER):
        p = an.PERSONAS[pid]
        m = data["persona"] == pid
        y = data.loc[m & (data["intent"] != "No answer"), "intent"].isin(YES).mean() if m.any() else np.nan
        col.markdown(
            f'<div class="insight" style="border-left:6px solid {p["color"]};background:{tint(p["color"])}">'
            f'<div style="font-size:1.8rem">{p["emoji"]}</div><div class="head">{p["name"]}</div>'
            f'<div class="body">{all_pcts[pid]}% of respondents · {fmt(y)} would download<br>'
            f'<i>{p["tagline"]}</i></div></div>', unsafe_allow_html=True)
    st.caption("See the Personas tab for full profiles.")

    stacked_100(intent, INTENT_ORDER, INTENT_COLORS, f"How likely are you to download an app like this? (n={n_intent})")

# ===========================================================================
# Personas
# ===========================================================================
with tabs[1]:
    st.subheader("Who's out there? Four data-driven personas")
    st.caption("Respondents were grouped by how they behave and what they feel, not by age or gender. "
               "Demographics and download intent were left out of the grouping, so the differences you see "
               "in them below are genuine findings.")

    with st.expander("ℹ️ How the personas were built (and how much to trust them)"):
        st.markdown(f"""
- Each person gets **9 behaviour scores**: {", ".join(an.DIMENSION_LABELS.values())}.
- The scores were standardised, and **k-means clustering** (4 groups, 100 restarts) was fitted on the
  111 responses collected by 6 Dec 2026. We also compared 2–6 groups. Four gave the clearest, most
  distinct profiles.
- **New responses are assigned automatically** to the nearest persona, so the page stays up to date.
- **Fit quality is moderate.** Each persona reappears in 55–66% of resampled datasets (bootstrap Jaccard 0.55–0.66),
  and about 15% of people sit between two personas. Read the personas as *tendencies*, not fixed boxes.
  That's normal for attitude data from about 100 people.
""")

    pdata = df.copy()
    pdata["pname"] = pdata["persona"].map(PERSONA_LABELS)
    present = [pid for pid in an.PERSONA_ORDER if (pdata["persona"] == pid).any()]

    # Size bar
    sizes = pdata["persona"].value_counts().reindex(present).fillna(0)
    fig = go.Figure()
    pcts = dict(zip(present, an.whole_percents(sizes.values)))
    for pid in present:
        share = sizes[pid] / sizes.sum()
        fig.add_trace(go.Bar(
            x=[share], y=[""], orientation="h", name=PERSONA_LABELS[pid], marker_color=PERSONA_COLORS[pid],
            marker_line=dict(color="white", width=2), text=[f"{pcts[pid]}%"], textposition="inside",
            insidetextanchor="middle", hovertemplate=f"<b>{PERSONA_LABELS[pid]}</b><br>{pcts[pid]}% · {int(sizes[pid])} people<extra></extra>"))
    fig.update_layout(title="Share of respondents", barmode="stack",
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, traceorder="normal"))
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False)
    show(fig, height=190)

    # Persona cards
    ind, meta = an.indicators(df, min_count=5)
    trait_cols = [k for k, (q, _) in meta.items() if q not in ("age", "gender", "intent", "persona")]

    def card(col, pid):
        p = an.PERSONAS[pid]
        m = df["persona"] == pid
        n = int(m.sum())
        sub_i = df.loc[m & answered_intent, "intent"]
        y, d = sub_i.isin(YES).mean() if len(sub_i) else np.nan, (sub_i == "Definitely would").mean() if len(sub_i) else np.nan
        top_age = df.loc[m, "age"].value_counts(normalize=True)
        g = df.loc[m, "gender"].value_counts(normalize=True)
        traits = []
        if n >= 3 and (~m).sum() > 0:
            inside, outside = ind.loc[m, trait_cols].mean(), ind.loc[~m, trait_cols].mean()
            gap = (inside - outside)[inside >= 0.3].sort_values(ascending=False).head(4)
            traits = [f"{an.label(*meta[k])}: <b>{inside[k]:.0%}</b> vs {outside[k]:.0%} of others" for k in gap.index]
        wants = share_multi(df[m], "features").head(3)
        want_txt = [f"{short(i)} ({r.pct:.0%})" for i, r in wants.iterrows()]
        col.markdown(
            f'<div class="persona" style="background:{tint(p["color"], .09)};border-top:6px solid {p["color"]}">'
            f'<div class="top"><div class="emoji">{p["emoji"]}</div><div><div class="name">{p["name"]}</div>'
            f'<div class="share">{n} people · {pcts.get(pid, 0)}% of respondents</div></div></div>'
            f'<div class="tagline">“{p["tagline"]}”</div><div class="story">{p["story"]}</div>'
            f'<div class="stats">'
            f'<div class="stat"><b>{fmt(y)}</b><span>would download</span></div>'
            f'<div class="stat"><b>{fmt(d)}</b><span>definitely</span></div>'
            f'<div class="stat"><b>{top_age.index[0] if len(top_age) else "–"}</b><span>most common age ({fmt(top_age.iloc[0]) if len(top_age) else "–"})</span></div>'
            f'<div class="stat"><b>{fmt(g.iloc[0]) if len(g) else "–"}</b><span>{(g.index[0].lower() if len(g) else "")} (largest gender group)</span></div>'
            f'</div>'
            f'<h5>What sets them apart (live)</h5><ul>{"".join(f"<li>{t}</li>" for t in traits) or "<li>Too few people in this filter</li>"}</ul>'
            f'<h5>Features they want most</h5><ul>{"".join(f"<li>{t}</li>" for t in want_txt)}</ul>'
            f'<h5>How to win them</h5><ul>{"".join(f"<li>{t}</li>" for t in p["win"])}</ul>'
            f'</div>', unsafe_allow_html=True)

    for i in range(0, len(present), 2):
        cols = st.columns(2)
        for col, pid in zip(cols, present[i:i + 2]):
            card(col, pid)

    # Dimension heatmap
    st.markdown("##### Persona fingerprints")
    _, z = an.assign_personas(df)
    prof = z.groupby(df["persona"]).mean().reindex(present)
    prof = prof[list(an.DIMENSION_LABELS)]
    fig = go.Figure(go.Heatmap(
        z=prof.values, x=list(an.DIMENSION_LABELS.values()), y=[PERSONA_LABELS[p] for p in prof.index],
        colorscale=DIV_SCALE, zmid=0, zmin=-1.5, zmax=1.5, xgap=3, ygap=3,
        text=[[("+" if v > 0 else "") + f"{v:.1f}" for v in row] for row in prof.values], texttemplate="%{text}",
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:+.2f} SD vs average<extra></extra>",
        colorbar=dict(title="vs avg (SD)", thickness=12)))
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=360)
    st.caption("Blue = well above the average respondent, red = well below (in standard deviations).")

    a, b = st.columns(2)
    with a:
        stacked_rows(pdata.loc[answered_intent, "persona"], pdata.loc[answered_intent, "intent"],
                     INTENT_ORDER, INTENT_COLORS, "Download intent by persona", row_order=present,
                     row_labels=PERSONA_LABELS)
    with b:
        stacked_rows(pdata["persona"], pdata["age"], AGE_ORDER, dict(zip(AGE_ORDER, ORD_BLUE_5)),
                     "Age mix by persona", row_order=present, row_labels=PERSONA_LABELS)
    a, b = st.columns(2)
    with a:
        gender_order = ["Female", "Male", "Not specified"]
        stacked_rows(pdata["persona"], pdata["gender"], gender_order,
                     {"Female": MAGENTA, "Male": VIOLET, "Not specified": NEUTRAL},
                     "Gender mix by persona", row_order=present, row_labels=PERSONA_LABELS)
    with b:
        disc_main = ["Search Instagram or TikTok", "Ask friends for suggestions", "Visit places I already know", "Google & other"]
        dd = pdata["discovery"].where(pdata["discovery"].isin(disc_main[:3]) | (pdata["discovery"] == "No answer"), "Google & other")
        stacked_rows(pdata["persona"], dd, disc_main, dict(zip(disc_main, SERIES)),
                     "How each persona finds places", row_order=present, row_labels=PERSONA_LABELS)

    st.markdown("##### Compare one persona with everyone else")
    pick = st.selectbox("Persona", present, format_func=PERSONA_LABELS.get, key="persona_pick")
    m = df["persona"] == pick
    if m.sum() >= 3 and (~m).sum() >= 3:
        inside, outside = ind.loc[m, trait_cols].mean(), ind.loc[~m, trait_cols].mean()
        gap = (inside - outside)
        top = pd.concat([gap.sort_values(ascending=False).head(8), gap.sort_values().head(4)])
        rows = pd.DataFrame({
            "label": [an.label(*meta[k]) for k in top.index], "with_a": inside[top.index].values,
            "without_a": outside[top.index].values, "n_a": int(m.sum()),
        })
        dumbbell(rows, f"Biggest differences: {PERSONA_LABELS[pick]} vs everyone else",
                 PERSONA_LABELS[pick], "Everyone else", color=PERSONA_COLORS[pick])
        st.caption("Top 8 rows: answers this persona gives far more often. Bottom 4: answers they give far less often.")
    else:
        st.info("Not enough people in this persona under the current filters.")

# ===========================================================================
# Relationships
# ===========================================================================
with tabs[2]:
    st.subheader("How the answers connect")
    st.caption("Every answer option was tested against every option from a different question "
               f"({len(links):,} pairs, Fisher's exact test). Because testing that many pairs throws up some "
               "chance results, each link carries a **q-value**: the false-discovery-adjusted p-value. "
               "q < 0.10 = strong evidence, q < 0.25 = moderate. With about 110 respondents, treat these as strong leads, not proof.")

    # --- What drives download intent
    st.markdown("##### 1 · What predicts wanting the app?")
    a, b = st.columns(2)
    sub = df[answered_intent].copy()
    with a:
        dgrp = pd.cut(sub["difficulty"], [0, 2, 3, 5], labels=["Easy (1–2)", "Neutral (3)", "Hard (4–5)"]).astype(str)
        stacked_rows(dgrp, sub["intent"], INTENT_ORDER, INTENT_COLORS,
                     "Intent by how hard discovery feels", row_order=["Easy (1–2)", "Neutral (3)", "Hard (4–5)"])
    with b:
        agrp = sub["agree"].map({"Never": "Never / rarely", "Rarely": "Never / rarely", "Sometimes": "Sometimes",
                                 "Frequently": "Frequently / very", "Very frequently": "Frequently / very"}).fillna("No answer")
        stacked_rows(agrp, sub["intent"], INTENT_ORDER, INTENT_COLORS,
                     "Intent by how often groups struggle to agree",
                     row_order=["Never / rarely", "Sometimes", "Frequently / very"])
    st.caption("Both pain points push people towards “definitely”. Doubters cluster among people who find "
               "discovery easy and rarely argue over plans.")

    # Intent drivers lollipop
    if answered_intent.sum() >= 20:
        ind_all, meta_all = an.indicators(df[answered_intent], min_count=8)
        y_def = (df.loc[answered_intent, "intent"] == "Definitely would")
        rows = []
        for k, (q, opt) in meta_all.items():
            if q in ("intent", "persona"):
                continue
            w, wo, n_a, p = rate(ind_all[k], y_def)
            rows.append(dict(label=an.label(q, opt), with_a=w, without_a=wo, n_a=n_a, p=p, diff=w - wo))
        drv = pd.DataFrame(rows).dropna()
        drv = pd.concat([drv.sort_values("diff", ascending=False).head(7), drv.sort_values("diff").head(5)])
        drv["note"] = drv["p"].map(lambda p: f"p = {p:.3f}")
        dumbbell(drv, "Who says “definitely would download”? (top boosters & dampeners)",
                 "People with this answer", "Everyone else", color=BLUE)
        st.caption("Single-variable comparisons (no adjustment for other factors). Hover for p-values.")

    # --- Strongest links
    st.markdown("##### 2 · The strongest links between answers")
    if links.empty:
        st.info("Not enough data under these filters.")
    else:
        demo = {"age", "gender"}
        strong = links[~(links.q_a.isin(demo) & links.q_b.isin(demo))].head(14).copy()
        strong["label"] = [f"{an.label(r.q_a, r.opt_a)}  →  {an.label(r.q_b, r.opt_b)}" for r in strong.itertuples()]
        strong["note"] = [evidence_badge(q) for q in strong["q"]]
        dumbbell(strong, "If someone gives answer A, how likely are they to give answer B?",
                 "Gave answer A", "Didn't give answer A", color=VIOLET)
        st.caption("Read each row as: among people who gave answer A (left of the arrow), the purple dot is the share "
                   "who also gave answer B. The gray dot is the share among everyone else. The wider the gap, the stronger the link.")

    # --- Question-level heatmap
    st.markdown("##### 3 · Which questions move together?")
    qcols = ("age", "gender", "freq", "company", "discovery", "difficulty", "agree", "intent", "persona")
    V, P = assoc_for(VERSION, IDX, qcols)
    names = [QUESTION_LABELS[c] for c in qcols]
    txt = [[("" if i == j else f"{V.iloc[i, j]:.2f}" + ("★" if P.iloc[i, j] < 0.05 else ""))
            for j in range(len(qcols))] for i in range(len(qcols))]
    zv = V.values.copy()
    np.fill_diagonal(zv, np.nan)
    fig = go.Figure(go.Heatmap(
        z=zv, x=names, y=names, colorscale=SEQ_BLUE, zmin=0, zmax=max(0.4, np.nanmax(zv)),
        text=txt, texttemplate="%{text}", xgap=2, ygap=2, hoverongaps=False,
        customdata=P.values, hovertemplate="<b>%{y}</b> × <b>%{x}</b><br>Cramér's V = %{z:.2f}<br>p = %{customdata:.3f}<extra></extra>",
        colorbar=dict(title="Strength", thickness=12)))
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=520)
    st.caption("Cramér's V: 0 = unrelated, 0.1 = weak, 0.3 = moderate, 0.5+ = strong. ★ = p < 0.05. "
               "Personas link strongly to discovery method and difficulty because those feed into them. "
               "Group friction and discovery difficulty are unrelated, so they are two separate needs.")

    # --- Two demographic patterns
    st.markdown("##### 4 · Demographic patterns")
    a, b = st.columns(2)
    with a:
        dd = df["discovery"].where(df["discovery"].isin(disc_main[:3]) | (df["discovery"] == "No answer"), "Google & other")
        stacked_rows(df["gender"], dd, disc_main, dict(zip(disc_main, SERIES)),
                     "How women and men find new places", row_order=["Female", "Male", "Not specified"])
    with b:
        comp_order = ["Friends", "Different groups depending on the occasion", "Family", "Partner", "Alone"]
        stacked_rows(df["age"], df["company"], comp_order,
                     {"Friends": BLUE, "Different groups depending on the occasion": ORANGE, "Family": AQUA,
                      "Partner": YELLOW, "Alone": NEUTRAL},
                     "Who people go out with, by age", row_order=AGE_ORDER)
    st.caption("19–22-year-olds go out almost only with friends. Teens go out more with family, and 26+ mix "
               "friends, partners and family. “Gender: not specified” comes mostly from under-18s.")

    # --- Full table
    st.markdown("##### 5 · Explore every link")
    if not links.empty:
        c1, c2 = st.columns([2, 1])
        qs = sorted(set(links.q_a) | set(links.q_b), key=lambda q: list(QUESTION_LABELS).index(q))
        focus = c1.multiselect("Only links involving…", qs, format_func=QUESTION_LABELS.get, placeholder="Any question")
        thr = c2.radio("Evidence level", ["q < 0.10 (strong)", "q < 0.25 (moderate)", "p < 0.05 (uncorrected)"],
                       index=1)
        t = links.copy()
        if focus:
            t = t[t.q_a.isin(focus) | t.q_b.isin(focus)]
        t = t[t.q < 0.10] if thr.startswith("q < 0.10") else t[t.q < 0.25] if thr.startswith("q < 0.25") else t[t.p < 0.05]
        out = pd.DataFrame({
            "People who…": [an.label(r.q_a, r.opt_a) for r in t.itertuples()],
            "…are more/less likely to say": [an.label(r.q_b, r.opt_b) for r in t.itertuples()],
            "With A": (t.with_a * 100).round(0).astype(int).astype(str) + "%",
            "Without A": (t.without_a * 100).round(0).astype(int).astype(str) + "%",
            "Lift": t.lift.round(2), "n (A)": t.n_a, "p": t.p.round(4), "q": t.q.round(3),
        })
        st.caption(f"{len(out)} links")
        st.dataframe(out, use_container_width=True, hide_index=True, height=420)

# ===========================================================================
# Who answered
# ===========================================================================
with tabs[3]:
    a, b = st.columns(2)
    with a:
        vbar(share_single(df, "age", AGE_ORDER), VIOLET, "Age group")
    with b:
        hbar(share_single(df, "gender"), MAGENTA, "Gender")
    a, b = st.columns(2)
    with a:
        hbar(share_single(df, "freq", FREQ_ORDER), BLUE, "How often do you go out?", ranked=False)
    with b:
        hbar(share_single(df, "company"), AQUA, "Who do you usually go out with?", highlight=1)
    ts = df.dropna(subset=["submitted"]).sort_values("submitted")
    if len(ts):
        fig = go.Figure(go.Scatter(
            x=ts["submitted"], y=list(range(1, len(ts) + 1)), mode="lines",
            line=dict(color=VIOLET, width=2), fill="tozeroy", fillcolor=tint(VIOLET, 0.12),
            hovertemplate="%{x|%b %d, %H:%M}<br><b>%{y} responses</b><extra></extra>"))
        fig.update_layout(title="Responses over time (cumulative)", hovermode="x unified")
        fig.update_yaxes(showgrid=True, gridcolor=GRID, rangemode="tozero")
        show(fig, height=300)

# ===========================================================================
# Going out
# ===========================================================================
with tabs[4]:
    a, b = st.columns(2)
    with a:
        hbar(acts, AQUA, "What do people enjoy doing? (% of respondents)", highlight=3)
    with b:
        hbar(disc, MAGENTA, "Don't know where to go? What do you do first?", highlight=1)
    dd = df["discovery"].where(df["discovery"].isin(disc_main[:3]) | (df["discovery"] == "No answer"), "Google & other")
    stacked_rows(df["age"], dd, disc_main, dict(zip(disc_main, SERIES)), "How each age group finds new places",
                 row_order=AGE_ORDER)

# ===========================================================================
# Pain points
# ===========================================================================
with tabs[5]:
    st.markdown("##### How hard is it to find interesting new places? (1 = very easy, 5 = very difficult)")
    dd_ = diff.value_counts().reindex([1, 2, 3, 4, 5]).fillna(0)
    labels = ["1 · Very easy", "2", "3 · Neutral", "4", "5 · Very difficult"]
    dd_tbl = pd.DataFrame({"count": dd_.values, "pct": (dd_ / max(dd_.sum(), 1)).values}, index=labels)
    stacked_100(dd_tbl, labels, dict(zip(labels, DIV_5[::-1])),
                f"Average {avg_diff:.1f}/5 · {pct_hard:.0%} find it hard vs {pct_easy:.0%} easy")
    a, b = st.columns(2)
    with a:
        hbar(frus, ORANGE, "Biggest frustrations when discovering somewhere new", highlight=3)
    with b:
        hbar(chal, VIOLET, "Biggest challenges when planning with friends", highlight=3)
    stacked_100(agree_tbl, AGREE_ORDER, dict(zip(AGREE_ORDER, DIV_5[::-1])),
                "How often is it hard to agree on where to go with friends?")

# ===========================================================================
# The app
# ===========================================================================
with tabs[6]:
    hbar(feat, BLUE, "Most valuable features (% of respondents, pick up to 5)", highlight=3)
    st.markdown("##### Which features matter to which persona?")
    top_feats = feat.head(10).index.tolist()
    rows_p = [pid for pid in an.PERSONA_ORDER if (df["persona"] == pid).any()]
    mat = pd.DataFrame({f: [has(df[df["persona"] == pid], "features", f).mean() for pid in rows_p] for f in top_feats},
                       index=rows_p)
    fig = go.Figure(go.Heatmap(
        z=mat.values, x=[short(f) for f in top_feats], y=[PERSONA_LABELS[p] for p in rows_p],
        colorscale=SEQ_BLUE, zmin=0, zmax=1, xgap=3, ygap=3,
        text=[[f"{v:.0%}" for v in r] for r in mat.values], texttemplate="%{text}",
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:.0%}<extra></extra>", colorbar=dict(tickformat=".0%", thickness=12)))
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=380)
    st.caption("“Places near me” is wanted across every persona. Explorers want almost everything, including group "
               "tools and visitor photos and videos. Negotiators argue the most over plans but mostly want "
               "budget filters, not group voting. Socialites pick fewer features and focus on location and vibe.")

    st.markdown("##### Problem → solution fit")
    st.caption("Does having a problem make people more likely to want the feature that solves it? Only group voting "
               "clearly does. Vibe, budget and photo features are wanted about equally by people with and without "
               "the matching frustration, so they're broad must-haves rather than targeted fixes.")
    pairs = [
        ("Hard to find places that match my interests or mood", "frustrations",
         "Filter by vibe or mood (chill, adventurous, romantic, competitive, etc.)", ORANGE),
        ("Difficult to find activities within my budget", "frustrations", "Filter by budget and price range", YELLOW),
        ("Not enough photos or videos to understand the experience", "frustrations",
         "See photos and videos from actual visitors", MAGENTA),
        ("Too many suggestions and no final decision", "challenges",
         "Create group plans and vote on activities with friends", VIOLET),
    ]
    cols = st.columns(4)
    for col, (pain, src, fix, color) in zip(cols, pairs):
        w, wo, n_a, _ = rate(has(df, src, pain), has(df, "features", fix))
        insight(col, "Pain → feature", f"{fmt(w)} vs {fmt(wo)}",
                f"Of people with <b>{short(pain).lower()}</b> (n={n_a}), {fmt(w)} want <b>{short(fix).lower()}</b>, "
                f"vs {fmt(wo)} of everyone else.", color,
                evidence_badge(lookup_q(links, src, pain, "features", fix)))

# ===========================================================================
# Explore
# ===========================================================================
with tabs[7]:
    st.markdown("##### Cross-tab explorer")
    st.caption("Pick two questions to compare. Each row adds up to 100% (multi-select questions show the % who picked each option).")
    options = {
        "Persona": "persona", "Age group": "age", "Gender": "gender", "How often they go out": "freq",
        "Who they go out with": "company", "How they find places": "discovery",
        "Discovery difficulty (1–5)": "difficulty", "Struggle to agree": "agree",
        "Download intent": "intent", "Activities enjoyed (multi)": "activities",
        "Frustrations (multi)": "frustrations", "Group challenges (multi)": "challenges",
        "Wanted features (multi)": "features",
    }
    orders = {"age": AGE_ORDER, "freq": FREQ_ORDER, "agree": AGREE_ORDER, "intent": INTENT_ORDER,
              "difficulty": [1, 2, 3, 4, 5], "persona": an.PERSONA_ORDER}
    single_opts = [k for k, v in options.items() if v not in MULTI]
    c1, c2 = st.columns(2)
    row_label = c1.selectbox("Rows", single_opts, index=0)
    col_label = c2.selectbox("Columns", list(options), index=list(options).index("Wanted features (multi)"))
    rcol, ccol = options[row_label], options[col_label]
    if rcol == ccol:
        st.info("Pick two different questions.")
    else:
        base = df[df[rcol].astype(str) != "No answer"]
        if ccol in MULTI:
            ex = base[[rcol, ccol]].explode(ccol).dropna()
            ex = ex[ex[ccol] != "Other"]
            counts = pd.crosstab(ex[rcol], ex[ccol])
            sizes = base[rcol].value_counts()
            pct_tbl = counts.div(sizes.reindex(counts.index), axis=0)
            pct_tbl = pct_tbl[pct_tbl.sum().sort_values(ascending=False).index]
        else:
            base = base[base[ccol].astype(str) != "No answer"]
            counts = pd.crosstab(base[rcol], base[ccol])
            pct_tbl = counts.div(counts.sum(axis=1), axis=0)
            if ccol in orders:
                keep = [o for o in orders[ccol] if o in pct_tbl.columns]
                pct_tbl, counts = pct_tbl[keep], counts[keep]
            sizes = base[rcol].value_counts()
        if rcol in orders:
            idx = [o for o in orders[rcol] if o in pct_tbl.index]
            pct_tbl, counts = pct_tbl.reindex(idx), counts.reindex(idx)
        counts = counts.reindex(columns=pct_tbl.columns)
        name_of = (lambda v: PERSONA_LABELS.get(v, v)) if rcol == "persona" else (lambda v: v)
        cname_of = (lambda v: PERSONA_LABELS.get(v, v)) if ccol == "persona" else (lambda v: short(v))
        y_labels = [f"{name_of(i)} (n={sizes.get(i, 0)})" for i in pct_tbl.index]
        x_labels = [cname_of(c) for c in pct_tbl.columns]
        fig = go.Figure(go.Heatmap(
            z=pct_tbl.values, x=x_labels, y=y_labels, colorscale=SEQ_BLUE, zmin=0,
            zmax=max(float(np.nanmax(pct_tbl.values)), 0.01),
            text=[[f"{v:.0%}" for v in row] for row in pct_tbl.values], texttemplate="%{text}",
            customdata=counts.values,
            hovertemplate="<b>%{y}</b><br>%{x}<br>%{z:.0%} · %{customdata} people<extra></extra>",
            xgap=2, ygap=2, colorbar=dict(tickformat=".0%", thickness=12)))
        fig.update_xaxes(tickangle=-35, side="bottom")
        fig.update_yaxes(autorange="reversed")
        show(fig, height=max(360, 46 * len(y_labels) + 220))
        with st.expander("Show as a table"):
            tbl = (pct_tbl * 100).round(0).astype("Int64").astype(str) + "%"
            tbl.index, tbl.columns = y_labels, x_labels
            st.dataframe(tbl, use_container_width=True)

st.divider()
st.caption(
    f"Live data from the “{SPREADSHEET_NAME}” Google Sheet · {N_ALL} responses · "
    "Only aggregates are shown; no personal details are displayed. "
    "Multi-select questions can add up to more than 100%."
)
