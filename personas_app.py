"""Personas dashboard: Streamlit.

A persona-only companion to app.py. Pulls live responses from the "App Survey"
Google Sheet, assigns every respondent to one of four data-driven personas
(see analysis.py / persona_model.json) and profiles each one. The
contact-details column is dropped on load and never shown.

Run locally:   streamlit run personas_app.py
"""

from pathlib import Path

import gspread
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as an
from survey_data import AGE_ORDER, AGREE_ORDER, FREQ_ORDER, INTENT_ORDER, SPREADSHEET_NAME, YES, clean, fetch_raw, short

CREDENTIALS_FILE = Path(__file__).parent / "credentials.json"

st.set_page_config(page_title="Survey Personas", page_icon="🧑‍🤝‍🧑", layout="wide")

# ---------------------------------------------------------------------------
# Colours (validated categorical order: blue, orange, aqua, yellow)
# ---------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, VIOLET = "#e87ba4", "#6250d6"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
NEUTRAL, MUTED = "#c9c8c3", "#9a9993"
SEQ_BLUE = ["#e4effc", "#b7d3f6", "#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
ORD_BLUE_5 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
ORD_BLUE_6 = ["#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#b7d3f6"]
DIV_5 = ["#e34948", "#f2a3a2", NEUTRAL, "#86b6ef", "#2a78d6"]
DIV_SCALE = [[0, "#e34948"], [0.25, "#f2a3a2"], [0.5, "#f0efec"], [0.75, "#86b6ef"], [1, "#2a78d6"]]
INTENT_COLORS = dict(zip(INTENT_ORDER, DIV_5))
GRID = "rgba(128,128,128,.15)"

st.markdown(
    """
<style>
.block-container {padding-top: 2rem;}
.hero {background: linear-gradient(120deg, #2a78d6 0%, #1baf7a 40%, #eda100 70%, #eb6834 100%);
       border-radius: 16px; padding: 28px 32px; color: #fff; margin-bottom: 1.2rem;}
.hero h1 {color:#fff; margin:0 0 .25rem 0; font-size: 2.1rem;}
.hero p {color: rgba(255,255,255,.95); margin:0; font-size: 1.05rem;}
.kpi {border-radius: 14px; padding: 16px 18px; border: 1px solid rgba(128,128,128,.18);
      background: rgba(128,128,128,.04); height: 100%;}
.kpi .label {font-size: .82rem; opacity: .75; text-transform: uppercase; letter-spacing: .04em;}
.kpi .value {font-size: 1.9rem; font-weight: 700; line-height: 1.2; margin: 4px 0;}
.kpi .sub {font-size: .85rem; opacity: .7;}
.insight {border-radius: 14px; padding: 16px 18px; margin-bottom: 14px;}
.insight .tag {font-size:.75rem; font-weight:700; text-transform:uppercase; letter-spacing:.06em;}
.insight .head {font-size: 1.12rem; font-weight: 700; margin: 4px 0;}
.insight .body {font-size: .93rem; opacity: .88;}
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


def insight(col, tag, head, body, accent):
    col.markdown(
        f'<div class="insight" style="border-left:6px solid {accent};background:{tint(accent)}">'
        f'<div class="tag" style="color:{accent}">{tag}</div><div class="head">{head}</div>'
        f'<div class="body">{body}</div></div>',
        unsafe_allow_html=True,
    )


def fmt(v) -> str:
    return "–" if v is None or pd.isna(v) else f"{v:.0%}"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _has_secrets() -> bool:
    try:
        return "gcp_service_account" in st.secrets
    except Exception:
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


def has(df, col, option) -> pd.Series:
    return df[col].map(lambda lst: option in lst)


def stacked_rows(rows, cats, cat_order, colors, title="", row_order=None, row_labels=None, label_min=0.11):
    """100% stacked horizontal bars: one bar per persona, segments = answer categories."""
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
            insidetextanchor="middle", textangle=0, customdata=ct[c],
            hovertemplate=f"<b>%{{y}}</b><br>{short(c)}: %{{x:.0%}} · %{{customdata}} people<extra></extra>",
        ))
    fig.update_layout(title=title, barmode="stack", bargap=0.3,
                      legend=dict(orientation="h", yanchor="top", y=-0.04, x=0, traceorder="normal"))
    fig.update_xaxes(range=[0, 1], showgrid=False, showticklabels=False)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=110 + 52 * len(ct) + 40)


def dumbbell(rows: pd.DataFrame, title: str, with_name: str, without_name: str, color=BLUE, without_color=MUTED):
    """rows: label, with_a, without_a. Two dots per row joined by a line."""
    rows = rows.iloc[::-1]
    fig = go.Figure()
    for _, r in rows.iterrows():
        fig.add_trace(go.Scatter(
            x=[r["without_a"], r["with_a"]], y=[r["label"]] * 2, mode="lines",
            line=dict(color="rgba(128,128,128,.45)", width=2), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=rows["without_a"], y=rows["label"], mode="markers", name=without_name,
        marker=dict(color=without_color, size=11, line=dict(color="white", width=2)),
        hovertemplate="%{y}<br>" + without_name + ": <b>%{x:.0%}</b><extra></extra>"))
    fig.add_trace(go.Scatter(
        x=rows["with_a"], y=rows["label"], mode="markers+text", name=with_name,
        marker=dict(color=color, size=13, line=dict(color="white", width=2)),
        text=[f"{v:.0%}" for v in rows["with_a"]], textposition="middle right", cliponaxis=False,
        hovertemplate="%{y}<br>" + with_name + ": <b>%{x:.0%}</b><extra></extra>"))
    fig.update_layout(title=title, legend=dict(orientation="h", yanchor="top", y=-0.06, x=0), hovermode="closest",
                      margin=dict(l=10, r=30, t=50, b=40))
    fig.update_xaxes(tickformat=".0%", range=[-0.02, 1.08], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    show(fig, height=110 + 46 * len(rows))


def persona_heatmap(df, col, title, present, labels, top=10, exclude=("Other",)):
    """Share of each persona picking each option of a multi-select question."""
    opts = df[col].explode().dropna()
    opts = opts[~opts.isin(exclude)].value_counts().head(top).index.tolist()
    if not opts:
        return
    mat = pd.DataFrame({o: [has(df[df["persona"] == pid], col, o).mean() for pid in present] for o in opts},
                       index=present)
    overall = [has(df, col, o).mean() for o in opts]
    hover = [[f"{v:.0%} vs {overall[j]:.0%} overall" for j, v in enumerate(r)] for r in mat.values]
    fig = go.Figure(go.Heatmap(
        z=mat.values, x=[short(o) for o in opts], y=[labels[p] for p in present],
        colorscale=SEQ_BLUE, zmin=0, zmax=1, xgap=3, ygap=3, customdata=hover,
        text=[[f"{v:.0%}" for v in r] for r in mat.values], texttemplate="%{text}",
        hovertemplate="<b>%{y}</b><br>%{x}: %{customdata}<extra></extra>",
        colorbar=dict(tickformat=".0%", thickness=12)))
    fig.update_layout(title=title)
    fig.update_xaxes(tickangle=-30)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=420)


# ---------------------------------------------------------------------------
# Load + filters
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

LABELS = {pid: an.persona_name(pid) for pid in an.PERSONA_ORDER}
COLORS = {pid: an.PERSONAS[pid]["color"] for pid in an.PERSONA_ORDER}

with st.sidebar:
    st.header("🎛️ Filters")
    st.caption("Filters apply to every tab.")
    ages = st.multiselect("Age group", [a for a in AGE_ORDER if a in set(data["age"])], placeholder="All ages")
    genders = st.multiselect("Gender", sorted(data["gender"].unique()), placeholder="All genders")
    freqs = st.multiselect("Goes out…", [f for f in FREQ_ORDER if f in set(data["freq"])], placeholder="Any frequency")
    st.divider()
    watch_for_new_responses(VERSION)
    if st.button("🔄 Refresh data"):
        sheet_version.clear()
        load_data.clear()
        st.rerun()

df = data.copy()
if ages:
    df = df[df["age"].isin(ages)]
if genders:
    df = df[df["gender"].isin(genders)]
if freqs:
    df = df[df["freq"].isin(freqs)]

N, N_ALL = len(df), len(data)
st.markdown(
    f"""<div class="hero"><h1>🧑‍🤝‍🧑 Who are our users?</h1>
<p>Four personas found in {N_ALL} survey responses, grouped by how people go out, find places and plan with
friends. Who they are, what bothers them, what they want, and how to win them.
{"" if N == N_ALL else f"<br><b>Filtered view: {N} respondents.</b>"}</p></div>""",
    unsafe_allow_html=True,
)
if N == 0:
    st.warning("No responses match these filters. Try removing one.")
    st.stop()
if N < 15:
    st.info(f"Only {N} respondents match these filters, so treat percentages with caution.")

present = [pid for pid in an.PERSONA_ORDER if (df["persona"] == pid).any()]
answered = df["intent"] != "No answer"
pdf = df.assign(pname=df["persona"].map(LABELS))
ind, meta = an.indicators(df, min_count=5)
trait_cols = [k for k, (q, _) in meta.items() if q not in ("age", "gender", "intent", "persona")]


def persona_stats(pid):
    m = df["persona"] == pid
    sub = df.loc[m & answered, "intent"]
    return dict(
        m=m, n=int(m.sum()), share=m.mean(),
        yes=sub.isin(YES).mean() if len(sub) else np.nan,
        definitely=(sub == "Definitely would").mean() if len(sub) else np.nan,
        hard=(df.loc[m, "difficulty"] >= 4).mean() if m.any() else np.nan,
        argue=df.loc[m, "agree"].isin(["Frequently", "Very frequently"]).mean() if m.any() else np.nan,
        contact=df.loc[m, "left_contact"].mean() if m.any() else np.nan,
    )


STATS = {pid: persona_stats(pid) for pid in present}
# Use whole-percent shares that add up to exactly 100% everywhere they are shown.
for pid, pct in zip(present, an.whole_percents([STATS[p]["n"] for p in present])):
    STATS[pid]["share"] = pct / 100

tabs = st.tabs(["✨ Overview", "🪪 Profiles", "🧬 Fingerprints", "👥 Demographics",
                "😤 Needs & pains", "📱 Features", "⚖️ Compare", "ℹ️ Method"])

# ===========================================================================
# Overview
# ===========================================================================
with tabs[0]:
    best = max(present, key=lambda p: (STATS[p]["yes"] if not pd.isna(STATS[p]["yes"]) else -1))
    biggest = max(present, key=lambda p: STATS[p]["n"])
    hardest = min(present, key=lambda p: (STATS[p]["yes"] if not pd.isna(STATS[p]["yes"]) else 2))
    c = st.columns(4)
    kpi(c[0], "Respondents", f"{N}", f"of {N_ALL} total" if N != N_ALL else "split into 4 personas", VIOLET)
    kpi(c[1], "Largest persona", f"{STATS[biggest]['share']:.0%}", LABELS[biggest], COLORS[biggest])
    kpi(c[2], "Most eager", fmt(STATS[best]["yes"]), f"{LABELS[best]} would download", COLORS[best])
    kpi(c[3], "Hardest to win", fmt(STATS[hardest]["yes"]), f"{LABELS[hardest]} would download", COLORS[hardest])

    st.write("")
    sizes = pd.Series({p: STATS[p]["n"] for p in present})
    fig = go.Figure()
    pcts = dict(zip(present, an.whole_percents(sizes.values)))
    for pid in present:
        share = sizes[pid] / sizes.sum()
        fig.add_trace(go.Bar(
            x=[share], y=[""], orientation="h", name=LABELS[pid], marker_color=COLORS[pid],
            marker_line=dict(color="white", width=2), text=[f"{pcts[pid]}%"], textposition="inside",
            insidetextanchor="middle",
            hovertemplate=f"<b>{LABELS[pid]}</b><br>{pcts[pid]}% · {int(sizes[pid])} people<extra></extra>"))
    fig.update_layout(title="Share of respondents in each persona", barmode="stack",
                      legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, traceorder="normal"))
    fig.update_xaxes(visible=False, range=[0, 1])
    fig.update_yaxes(visible=False)
    show(fig, height=190)

    st.markdown("##### The four personas at a glance")
    pc = st.columns(len(present))
    for col, pid in zip(pc, present):
        p, s = an.PERSONAS[pid], STATS[pid]
        col.markdown(
            f'<div class="insight" style="border-left:6px solid {p["color"]};background:{tint(p["color"])};min-height:210px">'
            f'<div style="font-size:1.8rem">{p["emoji"]}</div><div class="head">{p["name"]}</div>'
            f'<div class="body"><b>{s["share"]:.0%}</b> of respondents · <b>{fmt(s["yes"])}</b> would download<br>'
            f'<i>{p["tagline"]}</i></div></div>', unsafe_allow_html=True)

    a, b = st.columns([3, 2])
    with a:
        stacked_rows(pdf.loc[answered, "persona"], pdf.loc[answered, "intent"], INTENT_ORDER, INTENT_COLORS,
                     "How likely is each persona to download the app?", row_order=present, row_labels=LABELS)
    with b:
        st.markdown("##### What this means")
        if 3 in STATS:
            insight(st, "Launch audience",
                    f"Socialites: {fmt(STATS[3]['yes'])} would download, {fmt(STATS[3]['definitely'])} definitely",
                    "The most eager group, and they already discover places on social media, so they're reachable "
                    "with Instagram/TikTok content.", COLORS[3])
        if 1 in STATS:
            insight(st, "Biggest second wave",
                    f"Negotiators: {fmt(STATS[1]['share'])} of people, {fmt(STATS[1]['argue'])} often argue over plans",
                    "They don't scroll for ideas. Reach them through friends and referrals, and lead with budget "
                    "filters that work for the whole group.", COLORS[1])
        if 2 in STATS:
            insight(st, "Hardest sell",
                    f"Regulars: only {fmt(STATS[2]['yes'])} would download",
                    "Discovery isn't a problem for them. Don't build for them first; win them later with "
                    "‘trending near me’.", COLORS[2])

    st.markdown("##### Key numbers by persona")
    summary = pd.DataFrame({
        "Persona": [LABELS[p] for p in present],
        "People": [STATS[p]["n"] for p in present],
        "Share": [STATS[p]["share"] * 100 for p in present],
        "Would download": [STATS[p]["yes"] * 100 for p in present],
        "Definitely": [STATS[p]["definitely"] * 100 for p in present],
        "Find discovery hard (4–5)": [STATS[p]["hard"] * 100 for p in present],
        "Often argue over plans": [STATS[p]["argue"] * 100 for p in present],
        "Left contact for testing": [STATS[p]["contact"] * 100 for p in present],
    })
    pct_cols = [c for c in summary.columns if c not in ("Persona", "People")]
    st.dataframe(summary, hide_index=True, use_container_width=True,
                 column_config={c: st.column_config.ProgressColumn(c, format="%.0f%%", min_value=0, max_value=100)
                                for c in pct_cols})

# ===========================================================================
# Profiles
# ===========================================================================
with tabs[1]:
    st.subheader("Persona profiles")
    st.caption("Stories were written from the profiles when the personas were built. Every number on the cards is "
               "live and follows the sidebar filters.")

    def card(col, pid):
        p, s = an.PERSONAS[pid], STATS[pid]
        m = s["m"]
        top_age = df.loc[m, "age"].value_counts(normalize=True)
        g = df.loc[m, "gender"].value_counts(normalize=True)
        traits = []
        if s["n"] >= 3 and (~m).sum() > 0:
            inside, outside = ind.loc[m, trait_cols].mean(), ind.loc[~m, trait_cols].mean()
            gap = (inside - outside)[inside >= 0.3].sort_values(ascending=False).head(5)
            traits = [f"{an.label(*meta[k])}: <b>{inside[k]:.0%}</b> vs {outside[k]:.0%} of others" for k in gap.index]
        feats = df.loc[m, "features"].explode().dropna()
        feats = feats[feats != "Other"].value_counts().head(3)
        want = [f"{short(i)} ({v / max(s['n'], 1):.0%})" for i, v in feats.items()]
        frus = df.loc[m, "frustrations"].explode().dropna()
        frus = frus[~frus.isin(["Other", "I don't experience any particular frustration"])].value_counts().head(3)
        pains = [f"{short(i)} ({v / max(s['n'], 1):.0%})" for i, v in frus.items()]
        li = lambda items, empty="Too few people in this filter": "".join(f"<li>{t}</li>" for t in items) or f"<li>{empty}</li>"
        col.markdown(
            f'<div class="persona" style="background:{tint(p["color"], .09)};border-top:6px solid {p["color"]}">'
            f'<div class="top"><div class="emoji">{p["emoji"]}</div><div><div class="name">{p["name"]}</div>'
            f'<div class="share">{s["n"]} people · {s["share"]:.0%} of respondents</div></div></div>'
            f'<div class="tagline">“{p["tagline"]}”</div><div class="story">{p["story"]}</div>'
            f'<div class="stats">'
            f'<div class="stat"><b>{fmt(s["yes"])}</b><span>would download</span></div>'
            f'<div class="stat"><b>{fmt(s["definitely"])}</b><span>definitely</span></div>'
            f'<div class="stat"><b>{top_age.index[0] if len(top_age) else "–"}</b><span>most common age ({fmt(top_age.iloc[0]) if len(top_age) else "–"})</span></div>'
            f'<div class="stat"><b>{fmt(g.iloc[0]) if len(g) else "–"}</b><span>{(g.index[0].lower() if len(g) else "")} (largest gender group)</span></div>'
            f'</div>'
            f'<h5>What sets them apart</h5><ul>{li(traits)}</ul>'
            f'<h5>Top frustrations</h5><ul>{li(pains, "None reported")}</ul>'
            f'<h5>Features they want most</h5><ul>{li(want)}</ul>'
            f'<h5>How to win them</h5><ul>{li(p["win"])}</ul>'
            f'</div>', unsafe_allow_html=True)

    for i in range(0, len(present), 2):
        cols = st.columns(2)
        for col, pid in zip(cols, present[i:i + 2]):
            card(col, pid)

# ===========================================================================
# Fingerprints
# ===========================================================================
with tabs[2]:
    st.subheader("Persona fingerprints")
    st.caption("The 9 behaviour scores the personas were built from. Each cell shows how far the persona's average "
               "is from the average respondent, in standard deviations.")
    _, z = an.assign_personas(df)
    prof = z.groupby(df["persona"]).mean().reindex(present)[list(an.DIMENSION_LABELS)]
    fig = go.Figure(go.Heatmap(
        z=prof.values, x=list(an.DIMENSION_LABELS.values()), y=[LABELS[p] for p in prof.index],
        colorscale=DIV_SCALE, zmid=0, zmin=-1.5, zmax=1.5, xgap=3, ygap=3,
        text=[[("+" if v > 0 else "") + f"{v:.1f}" for v in row] for row in prof.values], texttemplate="%{text}",
        hovertemplate="<b>%{y}</b><br>%{x}: %{z:+.2f} SD vs average<extra></extra>",
        colorbar=dict(title="vs avg (SD)", thickness=12)))
    fig.update_xaxes(tickangle=-25)
    fig.update_yaxes(autorange="reversed")
    show(fig, height=360)
    st.caption("Blue = well above the average respondent, red = well below.")

    st.markdown("##### One persona's shape")
    pick = st.selectbox("Persona", present, format_func=LABELS.get, key="fp_pick")
    vals = prof.loc[pick].sort_values()
    fig = go.Figure(go.Bar(
        x=vals.values, y=[an.DIMENSION_LABELS[k] for k in vals.index], orientation="h",
        marker_color=[COLORS[pick] if v >= 0 else tint(COLORS[pick], .4) for v in vals.values],
        text=[("+" if v > 0 else "") + f"{v:.1f}" for v in vals.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.2f} SD vs average<extra></extra>"))
    fig.update_layout(title=f"{LABELS[pick]}: above / below the average respondent", showlegend=False, bargap=0.35)
    fig.update_xaxes(zeroline=True, zerolinecolor="rgba(128,128,128,.6)", showgrid=True, gridcolor=GRID,
                     title="standard deviations from average")
    show(fig, height=420)

    with st.expander("What each score measures"):
        st.markdown("""
- **Goes out often**: answer to “How often do you go out?”
- **Finds discovery hard**: the 1–5 difficulty rating.
- **Group friction**: how often they struggle to agree, plus group challenges such as “everyone wants something different”.
- **Budget-sensitive**: budget or price frustrations, budget as a group challenge, and wanting a budget filter.
- **Needs proof it's worth it**: “is it actually worth it?” and photo frustrations, plus wanting visitor photos and reviews.
- **Wants group/social tools**: group plans and voting, group recommendations, invites, following friends.
- **Explorer streak**: hidden gems, events, culture and workshops, plus pop-ups and trending places.
- **Into active fun**: sports, entertainment, outdoors.
- **Discovers via social media**: starts on Instagram/TikTok.
""")

# ===========================================================================
# Demographics
# ===========================================================================
with tabs[3]:
    st.subheader("Who is in each persona?")
    st.caption("Age and gender were not used to build the personas, so these differences emerged on their own.")
    a, b = st.columns(2)
    with a:
        stacked_rows(pdf["persona"], pdf["age"], AGE_ORDER, dict(zip(AGE_ORDER, ORD_BLUE_5)),
                     "Age mix", row_order=present, row_labels=LABELS)
    with b:
        stacked_rows(pdf["persona"], pdf["gender"], ["Female", "Male", "Not specified"],
                     {"Female": MAGENTA, "Male": VIOLET, "Not specified": NEUTRAL},
                     "Gender mix", row_order=present, row_labels=LABELS)
    a, b = st.columns(2)
    with a:
        stacked_rows(pdf["persona"], pdf["freq"], FREQ_ORDER, dict(zip(FREQ_ORDER, ORD_BLUE_6)),
                     "How often they go out", row_order=present, row_labels=LABELS, label_min=0.1)
    with b:
        comp = pdf["company"].value_counts()
        comp_order = [c for c in comp.index if c != "No answer"][:4]
        cc = pdf["company"].where(pdf["company"].isin(comp_order) | (pdf["company"] == "No answer"), "Other")
        comp_order = comp_order + (["Other"] if (cc == "Other").any() else [])
        stacked_rows(pdf["persona"], cc, comp_order, dict(zip(comp_order, SERIES + [NEUTRAL])),
                     "Who they go out with", row_order=present, row_labels=LABELS)
    a, b = st.columns(2)
    with a:
        disc_main = ["Search Instagram or TikTok", "Ask friends for suggestions", "Visit places I already know", "Google & other"]
        dd = pdf["discovery"].where(pdf["discovery"].isin(disc_main[:3]) | (pdf["discovery"] == "No answer"), "Google & other")
        stacked_rows(pdf["persona"], dd, disc_main, dict(zip(disc_main, SERIES)),
                     "How they find new places", row_order=present, row_labels=LABELS)
    with b:
        diff = pdf["difficulty"].astype("Int64").astype(str).replace("<NA>", "No answer")
        stacked_rows(pdf["persona"], diff, ["1", "2", "3", "4", "5"], dict(zip(["1", "2", "3", "4", "5"], ORD_BLUE_5)),
                     "How hard discovery feels (1 = easy, 5 = hard)", row_order=present, row_labels=LABELS)

# ===========================================================================
# Needs & pains
# ===========================================================================
with tabs[4]:
    st.subheader("What each persona struggles with")
    st.caption("Each cell is the share of that persona who picked the option. Hover to compare with everyone.")
    stacked_rows(pdf["persona"], pdf["agree"], AGREE_ORDER, dict(zip(AGREE_ORDER, ORD_BLUE_5)),
                 "How often they struggle to agree on plans with friends", row_order=present, row_labels=LABELS)
    persona_heatmap(df, "frustrations", "Frustrations when finding places", present, LABELS,
                    exclude=("Other", "I don't experience any particular frustration"))
    persona_heatmap(df, "challenges", "Biggest challenges when planning in a group", present, LABELS,
                    exclude=("Other", "We generally don't have difficulty deciding"))
    persona_heatmap(df, "activities", "Activities they enjoy", present, LABELS)

# ===========================================================================
# Features
# ===========================================================================
with tabs[5]:
    st.subheader("What each persona wants from the app")
    persona_heatmap(df, "features", "Most valuable features by persona", present, LABELS, top=12)

    st.markdown("##### Each persona's signature feature")
    st.caption("The feature each persona wants most *more than everyone else does* (biggest gap vs the rest).")
    feat_keys = [k for k, (q, _) in meta.items() if q == "features"]
    cols = st.columns(len(present))
    for col, pid in zip(cols, present):
        m = STATS[pid]["m"]
        if m.sum() < 3 or (~m).sum() < 3 or not feat_keys:
            col.info("Too few people.")
            continue
        inside, outside = ind.loc[m, feat_keys].mean(), ind.loc[~m, feat_keys].mean()
        k = (inside - outside).idxmax()
        if inside[k] - outside[k] >= 0.05:
            insight(col, LABELS[pid], short(meta[k][1]),
                    f"<b>{inside[k]:.0%}</b> of this persona want it, vs {outside[k]:.0%} of everyone else.", COLORS[pid])
        else:
            k = inside.idxmax()
            insight(col, LABELS[pid], f"No stand-out. Top pick: {short(meta[k][1])}",
                    f"This persona picks fewer features than others, so nothing is more popular here than elsewhere. "
                    f"Their favourite: <b>{inside[k]:.0%}</b> (vs {outside[k]:.0%} of everyone else).", COLORS[pid])

# ===========================================================================
# Compare
# ===========================================================================
with tabs[6]:
    st.subheader("Compare personas")
    mode = st.radio("Compare", ["One persona vs everyone else", "Two personas head-to-head"], horizontal=True)
    if mode == "One persona vs everyone else":
        pick = st.selectbox("Persona", present, format_func=LABELS.get, key="cmp_one")
        m = df["persona"] == pick
        other_m, other_name, other_color = ~m, "Everyone else", MUTED
    else:
        c1, c2 = st.columns(2)
        pick = c1.selectbox("Persona A", present, format_func=LABELS.get, key="cmp_a")
        rest = [p for p in present if p != pick]
        if not rest:
            st.info("Only one persona under the current filters.")
            st.stop()
        pick_b = c2.selectbox("Persona B", rest, format_func=LABELS.get, key="cmp_b")
        m, other_m = df["persona"] == pick, df["persona"] == pick_b
        other_name, other_color = LABELS[pick_b], COLORS[pick_b]
    if m.sum() >= 3 and other_m.sum() >= 3:
        inside, outside = ind.loc[m, trait_cols].mean(), ind.loc[other_m, trait_cols].mean()
        gap = inside - outside
        top = pd.concat([gap.sort_values(ascending=False).head(8), gap.sort_values().head(6)])
        top = top[~top.index.duplicated()]
        rows = pd.DataFrame({"label": [an.label(*meta[k]) for k in top.index],
                             "with_a": inside[top.index].values, "without_a": outside[top.index].values})
        dumbbell(rows, f"Biggest differences: {LABELS[pick]} vs {other_name}", LABELS[pick], other_name,
                 color=COLORS[pick], without_color=other_color)
        st.caption("Top rows: answers far more common in the first group. Bottom rows: answers far less common.")
    else:
        st.info("Not enough people in these personas under the current filters.")

# ===========================================================================
# Method
# ===========================================================================
with tabs[7]:
    st.subheader("How the personas were built")
    st.markdown(f"""
1. **Behaviour scores.** Each respondent gets 9 scores: {", ".join(an.DIMENSION_LABELS.values())}.
   Age, gender and download intent are **not** used, so differences in them are genuine findings.
2. **Clustering.** Scores were standardised and grouped with **k-means** (4 groups, 100 random restarts) on the
   111 responses collected by 6 Dec 2026. Solutions with 2–6 groups were compared; 4 gave the clearest, most
   distinct profiles.
3. **Live assignment.** The 4 persona centres are saved in `persona_model.json`. Every new response is assigned
   to the nearest centre, so names and stories stay stable while the numbers update.
""")
    c = st.columns(3)
    kpi(c[0], "Silhouette", "0.13", "moderate separation (−1 to 1 scale)", BLUE)
    kpi(c[1], "Stability", "55–66%", "how often each persona reappears in resampled data", ORANGE)
    kpi(c[2], "In-between", "≈15%", "of people sit between two personas", YELLOW)
    st.write("")
    st.info("**How to read them:** personas are *tendencies*, not fixed boxes. That's normal for attitude data from "
            "about 100 people. Use them to decide who to build and market for first, not to label individuals.")

    st.markdown("##### Which questions separate the personas most?")
    qs = {"How they find places": "discovery", "Struggle to agree": "agree", "Discovery difficulty": "difficulty",
          "How often they go out": "freq", "Download intent": "intent", "Gender": "gender",
          "Who they go out with": "company", "Age group": "age"}
    rows = []
    for lab, col in qs.items():
        x = df[col].astype("Int64").astype(str).replace("<NA>", "No answer") if col == "difficulty" else df[col]
        v, p, n = an.cramers_v(df["persona"].astype(str), x.astype(str))
        rows.append((lab, v, p, col in ("intent", "gender", "age", "company")))
    res = pd.DataFrame(rows, columns=["q", "v", "p", "outcome"]).sort_values("v")
    fig = go.Figure(go.Bar(
        x=res["v"], y=res["q"], orientation="h",
        marker_color=[ORANGE if o else BLUE for o in res["outcome"]],
        text=[f"{v:.2f}{' ★' if p < 0.05 else ''}" for v, p in zip(res["v"], res["p"])],
        textposition="outside", cliponaxis=False, customdata=res["p"],
        hovertemplate="%{y}<br>Cramér's V = %{x:.2f}<br>p = %{customdata:.3f}<extra></extra>"))
    fig.update_layout(title="Strength of link with persona (Cramér's V)", showlegend=False, bargap=0.35)
    fig.update_xaxes(range=[0, max(0.8, res["v"].max() * 1.2)], showgrid=True, gridcolor=GRID)
    show(fig, height=380)
    st.caption("Blue = questions that fed into the scores (expected to be strong). Orange = questions NOT used to "
               "build the personas, so a link here is a real finding. ★ = p < 0.05. "
               "0 = no link, 0.1 weak, 0.3 moderate, 0.5+ strong.")
