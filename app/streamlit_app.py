"""Good shot vs best shot — coach app.

    pip install -r requirements.txt && pip install ".[app]"
    streamlit run app/streamlit_app.py

On first launch the app downloads the SkillCorner open data (~400 MB) and trains the
models (about a minute); later launches start in a few seconds.
"""
import json
import sys
from html import escape
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

try:
    import shotvalue  # noqa: F401,E402
except ImportError:                       # not pip-installed (e.g. Streamlit Community Cloud): use the repo's src/
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shotvalue import gamestats as G, paths, plots  # noqa: E402

st.set_page_config(page_title="Good shot vs best shot", page_icon="🏀", layout="wide")
FT = 0.3048                                   # SkillCorner data are in feet; distances are shown in metres (FIBA)
HOME_C, AWAY_C = "#4cc38a", "#8c8cf7"         # team colours (home green, away violet), as on sports score apps
BG, CARD, LINE, TEXT, MUTED = "#111318", "#1b1e24", "#2a2e36", "#e6e8eb", "#8a909c"

st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1250px;}}
.sv-card {{background:{CARD}; border:1px solid {LINE}; border-radius:16px; padding:16px 18px; margin-bottom:14px;}}
.sv-meta {{text-align:center; color:{MUTED}; font-size:13px; margin-bottom:8px;}}
.sv-meta b {{color:{TEXT}; background:{LINE}; padding:2px 10px; border-radius:10px; font-weight:600;}}
.sv-score {{display:flex; align-items:center; justify-content:space-between; gap:6px;}}
.sv-team {{flex:1; text-align:center; font-weight:700; font-size:15px; color:{TEXT};}}
.sv-badge {{width:54px; height:54px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center;
            font-weight:800; font-size:17px; color:#0f1115; margin-bottom:6px;}}
.sv-big {{font-size:46px; font-weight:800; letter-spacing:1px; white-space:nowrap; text-align:center;}}
.sv-big .lose {{color:{MUTED};}} .sv-big .win {{color:{TEXT};}}
.sv-final {{color:{MUTED}; font-size:13px; text-align:center;}}
.sv-q {{display:grid; grid-template-columns: 1.6fr repeat(var(--n), 1fr) 1fr; gap:2px; margin-top:12px; font-size:13px;
        color:{MUTED}; text-align:center;}}
.sv-q div {{padding:3px 0;}} .sv-q .t {{text-align:left; color:{TEXT};}} .sv-q .tot {{color:{TEXT}; font-weight:700;}}
.sv-h {{font-weight:700; font-size:16px; color:{TEXT}; margin:2px 0 10px 0;}}
.sv-row {{margin:12px 0;}}
.sv-top {{display:flex; justify-content:space-between; align-items:baseline; font-size:14px; color:{TEXT};}}
.sv-top .lab {{flex:1; text-align:center; color:#c9ccd1; font-weight:600; font-size:13px; padding:0 6px;}}
.sv-top .v {{min-width:72px;}} .sv-top .v.r {{text-align:right;}}
.sv-top .best {{font-weight:800;}}
.sv-bars {{display:flex; gap:10px; margin-top:5px;}}
.sv-half {{flex:1; height:6px; background:{LINE}; border-radius:3px; overflow:hidden; display:flex;}}
.sv-half.l {{justify-content:flex-end;}}
.sv-moment {{border-left:3px solid var(--c); padding:6px 10px; margin:8px 0; background:{BG}; border-radius:6px; font-size:13.5px;}}
.sv-moment .n {{color:{MUTED}; font-size:12px;}}
.sv-kpi {{background:{CARD}; border:1px solid {LINE}; border-radius:12px; padding:10px 12px; margin-bottom:8px;}}
.sv-kpi .k {{color:{MUTED}; font-size:12.5px;}} .sv-kpi .x {{font-size:24px; font-weight:800; color:{TEXT};}}
.sv-kpi .s {{color:{MUTED}; font-size:11.5px;}}
.sv-legend {{color:{MUTED}; font-size:12.5px;}}
@media (max-width: 640px) {{
  .sv-big {{font-size:34px;}} .sv-badge {{width:42px; height:42px; font-size:14px;}} .sv-team {{font-size:13px;}}
  .sv-top .v {{min-width:58px; font-size:13px;}} .sv-card {{padding:12px;}}
}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------- data (cached)
@st.cache_resource(show_spinner=False)
def engine():
    """Data + models, loaded once per server (no Streamlit calls inside: cached functions replay them)."""
    from shotvalue import ShotValue, download
    if not (paths.DATA_DIR / "matches").is_dir():
        download.download(verbose=False)          # SkillCorner open data from GitHub, ~400 MB
    return ShotValue(verbose=False)               # trains the models on first launch (about a minute)


@st.cache_data(show_spinner=False)
def games():
    m = json.loads((paths.DATA_DIR / "matches.json").read_text(encoding="utf-8"))
    return {g["id"]: f"{g['home_team']['name']} {g['home_score']}–{g['away_score']} {g['away_team']['name']}"
            for g in sorted(m, key=lambda g: g["date_time"])}


@st.cache_data(show_spinner="Building the game index…")
def game_index(game_id):
    return engine().match_index(game_id)


@st.cache_data(show_spinner=False)
def game_data(game_id):
    sv = engine()
    info = G.game_info(game_id)
    idx = game_index(game_id)
    stats, _ = G.team_stats(game_id, idx, sv.decisions, sv.shots, info)
    league = sv.skill.drop_duplicates("zone").set_index("zone").league_zone_fg
    zones = {side: G.zone_table(game_id, info[f"{side}_id"], sv.shots, league) for side in ("home", "away")}
    return info, G.quarter_scores(game_id, info), stats, zones, G.flow(idx, info)


@st.cache_data(show_spinner=False)
def season_kpis():
    d = engine().decisions
    flagged = d.better_pass | d.too_early
    alt = np.fmax(d.best_pass.fillna(0), d.keep_value.fillna(0))
    return {"shots": len(d), "games": d.gameId.nunique(), "good": (~flagged).mean(), "pass": d.better_pass.mean(),
            "early": d.too_early.mean(), "excellent": (d.gap >= 0.4).mean(),
            "left": float((alt - d.xpts_taken)[flagged].sum()) / d.gameId.nunique() / 2}


@st.cache_data(show_spinner=False)
def summary():
    f = paths.CACHE_DIR / "summary.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


# ---------------------------------------------------------------------------- small HTML components
def initials(name):
    w = [x for x in str(name).replace("-", " ").split() if x[:1].isalpha()]
    return (w[0][0] + w[-1][0]).upper() if len(w) > 1 else str(name)[:2].upper()


def scoreboard(info, q):
    h, a = info["home_score"], info["away_score"]
    hw, aw = ("win", "lose") if h > a else ("lose", "win")
    cells = "".join(f"<div>{c}</div>" for c in q.index)

    def qrow(side):
        return (f"<div class='t'>{escape(info[side])}</div>" + "".join(f"<div>{v}</div>" for v in q[side])
                + f"<div class='tot'>{info[side + '_score']}</div>")

    st.markdown(f"""
<div class="sv-card">
  <div class="sv-meta">{escape(info['competition'])} &nbsp;·&nbsp; <b>{info['date']}</b></div>
  <div class="sv-score">
    <div class="sv-team"><div class="sv-badge" style="background:{HOME_C}">{initials(info['home'])}</div><br>{escape(info['home'])}</div>
    <div><div class="sv-big"><span class="{hw}">{h}</span> – <span class="{aw}">{a}</span></div><div class="sv-final">Finished</div></div>
    <div class="sv-team"><div class="sv-badge" style="background:{AWAY_C}">{initials(info['away'])}</div><br>{escape(info['away'])}</div>
  </div>
  <div class="sv-q" style="--n:{len(q)}"><div></div>{cells}<div class="tot">T</div>{qrow('home')}{qrow('away')}</div>
</div>""", unsafe_allow_html=True)


def compare_bars(stats, title, rows=None):
    """Home vs away bars, the better side highlighted in its team colour (as on score apps)."""
    t = stats if rows is None else stats.set_index("label").loc[rows].reset_index()
    out = [f"<div class='sv-card'><div class='sv-h'>{title}</div>"]
    for r in t.itertuples():
        hn, an = float(r.home_num), float(r.away_num)
        tot = abs(hn) + abs(an)
        hs, as_ = (abs(hn) / tot, abs(an) / tot) if tot else (0, 0)
        hb = r.better == "none" or ((hn > an) if r.better == "high" else (hn < an))
        ab = r.better == "none" or ((an > hn) if r.better == "high" else (an < hn))
        hc = HOME_C if hb else "#3a6b55"
        ac = AWAY_C if ab else "#4b4b80"
        out.append(f"<div class='sv-row'><div class='sv-top'><span class='v {'best' if hb and r.better != 'none' else ''}'>{r.home}</span>"
                   f"<span class='lab'>{escape(r.label)}</span><span class='v r {'best' if ab and r.better != 'none' else ''}'>{r.away}</span></div>"
                   f"<div class='sv-bars'><div class='sv-half l'><div style='width:{hs:.0%};background:{hc}'></div></div>"
                   f"<div class='sv-half'><div style='width:{as_:.0%};background:{ac}'></div></div></div></div>")
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def kpi(label, value, sub=""):
    st.markdown(f"<div class='sv-kpi'><div class='k'>{label}</div><div class='x'>{value}</div>"
                f"<div class='s'>{sub}</div></div>", unsafe_allow_html=True)


def momentum(fl, info):
    """Expected points of every possession, home up / away down, through the game (hover for details)."""
    fig = go.Figure()
    for side, sign, col in (("home", 1, HOME_C), ("away", -1, AWAY_C)):
        f = fl[fl.side == side]
        txt = [f"#{n} · {escape(str(o))}<br>{escape(str(p))}<br>xPts {x:.2f} · scored {pt}"
               for n, o, p, x, pt in zip(f["#"], f.Outcome, f.Player, f["Expected points"], f.Points)]
        fig.add_bar(x=f.t, y=sign * f["Expected points"], marker_color=col, width=0.32, name=info[side],
                    hovertext=txt, hoverinfo="text")
    end = max(40, float(fl.t.max()) + 0.5)
    for q in range(1, int(np.ceil(end / 10))):
        fig.add_vline(x=q * 10, line_color=LINE, line_width=1)
    fig.update_layout(height=230, margin=dict(l=6, r=6, t=6, b=6), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False, bargap=0, font=dict(color=MUTED, size=11),
                      xaxis=dict(title=None, tickvals=[5, 15, 25, 35], ticktext=["Q1", "Q2", "Q3", "Q4"],
                                 showgrid=False, zeroline=False, range=[0, end], fixedrange=True),
                      yaxis=dict(title=None, showgrid=False, zeroline=True, zerolinecolor=LINE, fixedrange=True,
                                 tickvals=[-2, 0, 2], ticktext=["2", "0", "2"], range=[-3.4, 3.4]))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def shotmaps(zones, info):
    cols = st.columns(2)
    for c, side, colr in zip(cols, ("home", "away"), (HOME_C, AWAY_C)):
        fig, ax = plt.subplots(figsize=(4.0, 3.1), dpi=110)
        plots.zone_shotmap(zones[side], ax=ax, color=colr)
        fig.tight_layout(pad=0.1)
        c.markdown(f"<div class='sv-legend' style='color:{colr};font-weight:700'>{escape(info[side])}</div>",
                   unsafe_allow_html=True)
        c.pyplot(fig, clear_figure=True, use_container_width=False)
    st.markdown("<div class='sv-legend'>Made / attempted field goals per zone. Brighter = better than the league "
                "average in that zone.</div>", unsafe_allow_html=True)


def moments(game_id, info):
    """The three most costly decisions and the three best ones of the game."""
    sv = engine()
    idx = game_index(game_id)
    d = sv.decisions[sv.decisions.gameId == int(game_id)].copy()
    d["num"] = d.index.map(idx[idx.shotId != ""].set_index("shotId")["#"])
    d = d.dropna(subset=["num"])

    def line(r, good):
        col = HOME_C if r.offTeamId == info["home_id"] else AWAY_C
        who = f"#{sv.jerseys.get(r.shooterId, '?')} {sv.names.get(r.shooterId, '?')}"
        if good:
            tail = f"shot {r.xpts_taken:.2f} · best pass only {r.best_pass:.2f}"
        elif r.better_pass:
            tail = f"shot {r.xpts_taken:.2f} vs pass to #{sv.jerseys.get(r.best_pass_player, '?')} {r.best_pass:.2f}"
        else:
            tail = f"shot {r.xpts_taken:.2f} vs keep the ball {r.keep_value:.2f}"
        return (f"<div class='sv-moment' style='--c:{col}'><div class='n'>Play #{int(r.num)} · Q{int(r.period)}</div>"
                f"<b>{escape(who)}</b> · {escape(r.complexShotType)} {'made' if r.outcome else 'missed'}<br>{tail}</div>")

    c1, c2 = st.columns(2)
    c1.markdown("<div class='sv-card'><div class='sv-h'>Costliest decisions</div>"
                + "".join(line(r, False) for _, r in d.sort_values("gap").head(3).iterrows()) + "</div>",
                unsafe_allow_html=True)
    c2.markdown("<div class='sv-card'><div class='sv-h'>Best decisions</div>"
                + "".join(line(r, True) for _, r in d.sort_values("gap", ascending=False).head(3).iterrows())
                + "</div>", unsafe_allow_html=True)
    st.caption("Find them in the Plays tab by their number.")


# ---------------------------------------------------------------------------- shot detail
def replay_path(shot_id, game_id=None, number=None):
    """Pre-rendered clip of the coach tool if it exists, else the app's own replay cache."""
    if game_id is not None and number is not None:
        pre = paths.HOME / "matchs" / str(game_id) / "clips" / f"action_{int(number):03d}.mp4"
        if pre.exists():
            return pre
    return paths.CACHE_DIR / "app_replays" / f"{shot_id}.mp4"


def shot_detail(shot_id, game_id=None, number=None, key=""):
    sv = engine()
    d = sv.decisions.loc[shot_id] if shot_id in sv.decisions.index else None
    s = sv.shots.set_index("id").loc[shot_id]
    who = f"#{sv.jerseys.get(s.shooterId, '?')} {sv.names.get(s.shooterId, '?')}"
    st.subheader(f"{who} · {s.complexShotType} {'made' if s.outcome else 'missed'}")
    if d is None:
        st.info("No decision for this shot (tip-in or heave beyond 35 ft).")
        return
    (st.warning if (d.better_pass or d.too_early) else st.success)(f"**Verdict:** {sv.verdict(shot_id)}")
    m = st.columns(4)
    m[0].metric("Shot taken", f"{d.xpts_taken:.2f}", border=True,
                help="Expected points of the shot actually taken: SkillCorner shotQuality, adjusted for who is shooting, "
                     "free throws included")
    m[1].metric("Best pass", "—" if d.best_pass != d.best_pass else f"{d.best_pass:.2f}", border=True,
                help="Expected points of the best pass, turnover risk included")
    m[2].metric("Keep the ball", f"{d.keep_value:.2f}", border=True,
                help="Value of running more offence, given the time left")
    m[3].metric("Shot clock", "—" if d.shotClock != d.shotClock else f"{d.shotClock:.1f} s", border=True)

    left, right = st.columns([1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        sv.snapshot(shot_id, ax=ax, dark=True)
        fig.tight_layout(pad=0.3)
        st.pyplot(fig, clear_figure=True)
    with right:
        path = replay_path(shot_id, game_id, number)
        if path.exists():
            st.video(str(path))
        elif st.button("▶ Build the live replay (about 30 s)", key=f"rp_{key}{shot_id}"):
            with st.spinner("Rendering the replay from the tracking data…"):
                sv.replay(shot_id, path)
            st.rerun()
        else:
            st.caption("The live replay shows the value of every option, moment by moment, until the release.")
    opts = sv.shot_options(shot_id)
    jersey = [("" if p != p else str(sv.jerseys.get(p, ""))) for p in opts.playerId]
    table = pd.DataFrame({"Option": opts.option, "Player": opts.player.fillna(""), "#": jersey,
                          "Expected points": opts.xpts, "Make prob.": opts.xfg, "Turnover risk": opts.p_perte,
                          "To the rim (m)": opts.distance * FT, "Closest defender (m)": opts.d1 * FT})
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Option": st.column_config.TextColumn(pinned=True),
                                "#": st.column_config.TextColumn(width="small"),
                                "Expected points": st.column_config.NumberColumn(format="%.2f"),
                                "Make prob.": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                "Turnover risk": st.column_config.NumberColumn(format="%.3f"),
                                "To the rim (m)": st.column_config.NumberColumn(format="%.1f"),
                                "Closest defender (m)": st.column_config.NumberColumn(format="%.1f")})


# ---------------------------------------------------------------------------- page
with st.spinner("Loading the data and the models… (first launch: download ~400 MB + one minute of training)"):
    sv = engine()
g = games()
k = season_kpis()
with st.sidebar:
    st.markdown("### 🏀 Good shot vs best shot")
    game_id = st.selectbox("Select your game", list(g), format_func=g.get)
    st.markdown(f"<div class='sv-legend' style='margin:14px 0 6px'>ALL {k['games']} TRACKED GAMES</div>",
                unsafe_allow_html=True)
    kpi("Shots analysed", f"{k['shots']:,}")
    kpi("Excellent choices", f"{k['excellent']:.0%}", "the shot beat every pass by ≥ 0.4 pt")
    kpi("Good shot decisions", f"{k['good']:.0%}", "the shot was the best option (within 0.2 pt)")
    kpi("A pass was clearly better", f"{k['pass']:.0%}", "a teammate was worth ≥ 0.2 pt more")
    kpi("Shot taken too early", f"{k['early']:.0%}", "keeping the ball was worth ≥ 0.2 pt more")
    kpi("xPts left on the table", f"{k['left']:.1f}", "per team and game, on flagged shots")
    st.caption("Data: SkillCorner open data (Liga ACB 2025-26). Code: MIT licence.")

info, q, stats, zones, fl = game_data(game_id)
scoreboard(info, q)

tab_over, tab_plays, tab_shots, tab_method = st.tabs(["📊 Overview", "🎬 Plays", "🎯 All shots", "📐 How it works"])

with tab_over:
    st.markdown("<div class='sv-h'>Game flow · expected points of every possession</div>", unsafe_allow_html=True)
    momentum(fl, info)
    st.markdown(f"<div class='sv-legend'><span style='color:{HOME_C}'>▲ {escape(info['home'])}</span> &nbsp; "
                f"<span style='color:{AWAY_C}'>▼ {escape(info['away'])}</span> · one bar per possession, height = "
                "expected points (hover or tap for the play)</div>", unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    with c1:
        compare_bars(stats, "Scoring", ["Possessions", "Points per possession", "Expected points (xPts)",
                                        "Field goals", "Three pointers", "Turnovers", "Transition possessions",
                                        "Second chances"])
    with c2:
        compare_bars(stats, "Shot decisions", ["Shot value (xPts per shot)", "Good shot decisions",
                                               "Excellent choices", "Better pass missed", "Shots taken too early",
                                               "xPts left on the table"])
    st.markdown("<div class='sv-h'>Team shot maps</div>", unsafe_allow_html=True)
    shotmaps(zones, info)
    moments(game_id, info)

with tab_plays:
    idx = game_index(game_id)
    COLS = ["#", "Key action", "Quarter", "Clock", "Score", "Offense", "Player", "Outcome", "Points", "Expected points",
            "Verdict", "Context", "Offensive build-up", "Defense"]
    with st.expander(f"Filters · {len(idx)} possessions, {(idx['Key action'] != '').sum()} key actions ★"):
        c1, c2, c3 = st.columns([1, 1.4, 1])
        quarters = c1.multiselect("Quarter", list(dict.fromkeys(idx.Quarter)))
        team = c2.selectbox("Offense", ["Both teams", *sorted(idx.Offense.unique())])
        key_only = c3.toggle("Key actions only")
        text = st.text_input("Search", placeholder="player, pick, switch, too early…")
    view = idx
    if quarters:
        view = view[view.Quarter.isin(quarters)]
    if team != "Both teams":
        view = view[view.Offense == team]
    if key_only:
        view = view[view["Key action"] != ""]
    if text:
        view = view[view[COLS].astype(str).apply(lambda col: col.str.contains(text, case=False)).any(axis=1)]
    sel = st.dataframe(view[COLS], hide_index=True, use_container_width=True, height=360,
                       on_select="rerun", selection_mode="single-row", key=f"idx_{game_id}",
                       column_config={"#": st.column_config.NumberColumn(width="small", pinned=True),
                                      "Key action": st.column_config.TextColumn(pinned=True),
                                      "Expected points": st.column_config.NumberColumn(format="%.2f")})
    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        r = view.iloc[rows[0]]
        st.divider()
        if r.shotId:
            shot_detail(r.shotId, game_id, r["#"], key="g")
        else:
            st.subheader(f"Possession {r['#']} · {r.Quarter} {r.Clock} · {r.Offense}")
            st.write(f"{r.Outcome} — build-up: {r['Offensive build-up']}; defence: {r['Defensive responses']}")
            clip = replay_path("", game_id, r["#"])
            if clip.exists():
                st.video(str(clip))
    else:
        st.info("Tap a row to see the ball handler's options and the live replay. Until then, the game at a glance:")
        compare_bars(stats, "Game at a glance", ["Points per possession", "Expected points (xPts)",
                                                 "Good shot decisions", "Better pass missed",
                                                 "xPts left on the table", "Turnovers"])

with tab_shots:
    d = sv.decisions.copy()
    d["Player"] = d.shooterId.map(sv.names)
    d["#"] = d.shooterId.map(sv.jerseys)
    d["Team"] = d.offTeamId.map(sv.teams)
    d["Game"] = d.gameId.map(g)
    d["Verdict"] = [(" · ".join(x for x, on in (("better pass", b), ("too early", t)) if on) or "good choice")
                    for b, t in zip(d.better_pass, d.too_early)]
    c1, c2, c3 = st.columns(3)
    team = c1.selectbox("Team", ["All", *sorted(d.Team.dropna().unique())], key="t2")
    if team != "All":
        d = d[d.Team == team]
    player = c2.selectbox("Player", ["All", *sorted(d.Player.dropna().unique())], key="p2")
    if player != "All":
        d = d[d.Player == player]
    verdict = c3.selectbox("Verdict", ["All", "better pass", "too early", "good choice"], key="v2")
    if verdict != "All":
        d = d[d.Verdict.str.contains(verdict)]
    show = d.reset_index().rename(columns={"index": "shotId"}).sort_values("gap")
    cols = {"Player": "Player", "#": "#", "Team": "Team", "complexShotType": "Shot type", "xpts_taken": "Shot taken",
            "best_pass": "Best pass", "gap": "Gap", "Verdict": "Verdict", "Game": "Game"}
    sel2 = st.dataframe(show[list(cols)].rename(columns=cols).round(2), hide_index=True, use_container_width=True,
                        height=360, on_select="rerun", selection_mode="single-row", key="shots")
    st.caption(f"{len(show)} shots of the {k['games']} games · sorted by gap (shot taken − best pass): "
               "the most costly decisions first.")
    rows2 = sel2.selection.rows if sel2 and sel2.selection else []
    if rows2:
        st.divider()
        shot_detail(show.iloc[rows2[0]].shotId, key="s")

with tab_method:
    st.markdown("""
#### What is a good shot?
Popovich: the shot most likely to go in. D'Antoni: the shot worth the most points. This app measures both, in
**expected points**, for **every option of the ball handler at the moment of the shot**, and asks whether the shot
was the best one.

#### How are expected points computed?
*Expected points = probability of scoring × points of the shot, plus the free throws it can draw.*

- **Shoot** (the shot actually taken): SkillCorner's shotQuality (the make probability), adjusted for **who is
  shooting** (his season FG% in that zone, computed without the 10 tracked games), × 2 or 3, plus free throws
  (foul probability × the league's 76.5% free-throw rate, and-ones included).
- **Pass** to a teammate: the shot he would take where he catches the ball, scored by our own model of the make
  probability (distance, angle, closest defenders, shot clock, shooter skill), after the defenders close out during
  the pass, then × (1 − probability that the pass is intercepted).
- **Keep the ball**: the average expected points of possessions that continue with that much time left
  (0.84 pt with 20 s left, 0.73 pt with 2 s).

In the *Plays* table, *Expected points* is the value of the whole possession: shotQuality of every shot it contained
plus its free throws.

#### Verdicts and key actions ★
- **better pass**: a pass was worth at least 0.2 pt more than the shot; **too early**: keeping the ball was.
- **Key actions ★** are the plays a coach should review first: *missed pass* (a pass was worth ≥ 0.3 pt more, a
  stricter bar than 0.2 to keep the list short), *too early* (both labels when both apply), *excellent choice* (the shot beat every pass by
  ≥ 0.4 pt) and every *turnover*.

#### Context
*Half court* = a set offense against a set defence; *transition* = the possession starts on a fast break;
*offensive rebound* = a second chance.
""")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    plots.popovich_dantoni(ax)
    st.pyplot(fig, clear_figure=True, use_container_width=False)
    st.caption("Season, all ACB games: mid-range shots go in more often than threes, but they are the least "
               "profitable shot in basketball.")
    s = summary()
    if s:
        st.markdown(f"Leave-one-game-out log loss: SkillCorner **{s.get('log_loss_skillcorner_shooter', 0):.3f}**, "
                    f"our portable model **{s.get('log_loss_student_shooter', 0):.3f}** (both with the shooter "
                    f"adjustment), zone average {s.get('log_loss_zone', 0):.3f}.")
