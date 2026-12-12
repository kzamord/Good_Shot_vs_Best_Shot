"""Video-coach index of a match: every chance numbered in order, with when it happened
(quarter, game clock, minute, position in the broadcast video), what the offence and the
defence did, how it ended, and the decision verdict. Key actions are starred so a coach
can jump straight to them.
"""
import html
import json

import numpy as np
import pandas as pd

from . import court as C
from . import sequences as sq
from . import tactics as T
from .data import load_rosters, load_table, canonical_ids
from .labels import actions_en

ATTACK_DROP = {"closeout"}           # offensive build-up: close-outs are a defensive action


def _mmss(seconds):
    if seconds is None or seconds != seconds:            # clock missing in the data
        return "—"
    seconds = max(float(seconds), 0)
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"


def _hhmmss(ms):
    if ms is None or ms != ms:
        return "—"
    s = int(ms // 1000)
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _quarter(p):
    return f"Q{int(p)}" if p <= 4 else f"OT{int(p) - 4}"


def chance_buildups(actions, last_n=3):
    """Offensive build-up of every chance (attack view, screens named), shot or not."""
    a = actions[~actions.action.isin(ATTACK_DROP)].sort_values("frame")
    seq = a.groupby("chanceId").action.apply(lambda s: sq._collapse(list(s)))
    return seq.map(lambda q: " → ".join(q[-last_n:]) if q else "")


# decisions from `pipeline.decisions` (English columns) -> names used by notebook 02 / this module
DECISION_COLUMNS_FR = {"xpts_taken": "xpts_pris", "best_pass": "meilleure_option", "best_pass_player": "option_joueur",
                       "best_pass_zone": "option_zone", "open_passes": "options_ouvertes", "gap": "ecart",
                       "better_pass": "mieux_a_cote", "xpts_taken_sk": "xpts_pris_sk", "time_left": "temps_restant",
                       "keep_value": "garder", "too_early": "trop_tot", "xpts_taken_model": "xpts_pris_modele",
                       "xfg_taken": "xfg_pris"}


def match_index(game_id, shots, decisions, key_gap=0.3):
    """One row per chance of the game, in order, with the verdict and the key-action flag."""
    decisions = decisions.rename(columns=DECISION_COLUMNS_FR)
    ch = load_table("chances", [game_id]).sort_values("startFrame").reset_index(drop=True)
    gd = load_rosters([game_id])
    alias = canonical_ids()
    gd["playerId"] = gd.playerId.map(lambda q: alias.get(q, q))
    names = gd.drop_duplicates("playerId").set_index("playerId").name.to_dict()
    teams = gd.drop_duplicates("teamId").set_index("teamId").teamName.to_dict()
    home_id = gd[gd.side == "home"].teamId.iloc[0]

    acts = sq.chance_actions([game_id])
    build = chance_buildups(acts)
    dact = sq.defensive_actions([game_id])
    dbuild = sq.defensive_buildups(dact).pattern
    switch = T.screen_switches()
    out = sq.chance_outcomes(shots)
    tov = load_table("turnovers", [game_id]).set_index("chanceId")
    s = shots[shots.gameId == game_id].copy()
    s["case"] = C.chess_square(s.x, s.y)
    last_shot = s.sort_values("startFrame").groupby("chanceId").tail(1).set_index("chanceId")

    rows = []
    for k, c in enumerate(ch.itertuples(), 1):
        elapsed = (min(c.period, 4) - 1) * 600 + max(c.period - 4, 0) * 300 + (600 if c.period <= 4 else 300) - c.startGameClock
        home_pts, away_pts = c.homeStartScore, c.awayStartScore
        row = {"#": k, "Quarter": _quarter(c.period), "Clock": _mmss(c.startGameClock),
               "Minute": "" if elapsed != elapsed else int(elapsed // 60) + 1, "Video": _hhmmss(c.startWallClock),
               "Score": f"{home_pts}-{away_pts}", "Offense": teams.get(c.offTeamId, "?"),
               "Context": "transition" if c.transition else ("offensive rebound" if c.startType in ("FGORB", "FTORB") else "half court"),
               "Offensive build-up": actions_en(build.get(c.id, "")) or "—",
               "Defense": "man-to-man with switches" if switch.get(c.id, 0) > 0 else "man-to-man",
               "Defensive responses": actions_en(dbuild.get(c.id, "")) or "—",
               "Outcome": "", "Player": "", "Square": "", "Points": int(out.points.get(c.id, 0)),
               "Expected points": round(float(out.points_attendus.get(c.id, 0)), 2),
               "Verdict": "", "Key action": "", "chanceId": c.id, "shotId": "", "gameId": game_id,
               "period": c.period, "startFrame": c.startFrame, "endFrame": c.endFrame}
        if c.id in last_shot.index:
            sh = last_shot.loc[c.id]
            made = "made" if sh.outcome else ("missed (fouled)" if sh.fouled else "missed")
            row.update({"Outcome": f"{'3-pt' if sh.three else '2-pt'} shot {made} ({sh.complexShotType})",
                        "Player": names.get(alias.get(sh.shooterId, sh.shooterId), "?"), "Square": sh.case,
                        "shotId": sh.id})
            if sh.id in decisions.index:
                d = decisions.loc[sh.id]
                missed = bool(d.mieux_a_cote and d.ecart <= -key_gap)
                early = bool(d.trop_tot)
                if missed or early:
                    # both labels when both apply: a shot taken too early is often also a missed pass
                    parts = []
                    if missed:
                        parts.append(f"better pass: {names.get(int(d.option_joueur), '?')} "
                                     f"({d.meilleure_option:.2f} vs {d.xpts_pris:.2f})")
                    if early:
                        parts.append(f"too early: keeping the ball was worth {d.garder:.2f} vs {d.xpts_pris_sk:.2f}")
                    row["Verdict"] = " · ".join(parts)
                    row["Key action"] = "★ " + " · ".join(k for k, on in (("missed pass", missed), ("too early", early)) if on)
                elif d.ecart >= 0.4:
                    row["Verdict"] = f"excellent choice ({d.xpts_pris:.2f}, best pass {d.meilleure_option:.2f})"
                    row["Key action"] = "★ excellent choice"
                else:
                    row["Verdict"] = "good choice" if d.ecart >= -0.2 else "questionable choice"
        elif c.outcome == "TO":
            t = tov.loc[[c.id]].iloc[0] if c.id in tov.index else None
            who = names.get(alias.get(t.turnedOverId, t.turnedOverId), "?") if t is not None and t.turnedOverId == t.turnedOverId else "?"
            steal = (f", stolen by {names.get(alias.get(t.stealerId, t.stealerId), '?')}"
                     if t is not None and t.stealerId == t.stealerId else "")
            row.update({"Outcome": f"turnover{steal}", "Player": who, "Key action": "★ turnover"})
        elif c.outcome == "FOU":
            row["Outcome"] = "foul"
        else:
            row["Outcome"] = {"Out of Bounds": "out of bounds", "EPD": "end of period", "JMP": "jump ball",
                              "FGM": "2-pt shot made", "FGX": "2-pt shot missed", "FGM3": "3-pt shot made",
                              "FGX3": "3-pt shot missed", "VIO": "violation"}.get(c.outcome, c.outcome)
        rows.append(row)
    idx = pd.DataFrame(rows)
    meta = {"gameId": game_id, "home": teams.get(home_id), "away": [v for k_, v in teams.items() if k_ != home_id][0]}
    return idx, meta


VISIBLE = ["#", "Quarter", "Clock", "Minute", "Video", "Score", "Offense", "Context", "Offensive build-up",
           "Defense", "Defensive responses", "Outcome", "Player", "Square", "Points", "Expected points", "Verdict",
           "Key action"]


def write_html(idx, meta, path, clips=None):
    """Self-contained page: filters (quarter, team, key actions, text search) + video for key actions."""
    clips = clips or {}
    data = idx[VISIBLE].copy()
    data["clip"] = idx["#"].map(clips).fillna("")
    records = json.dumps(data.to_dict(orient="records"), ensure_ascii=False)
    teams = sorted(idx.Offense.unique())
    quarters = list(dict.fromkeys(idx["Quarter"]))
    title = f"{meta['home']} – {meta['away']} · video index"
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>
:root{{--bg:#fcfcfb;--ink:#2b2a28;--muted:#6b6a66;--line:#e4e2dd;--key:#fff4d6;--acc:#2a78d6}}
body{{font-family:system-ui,sans-serif;background:var(--bg);color:var(--ink);margin:16px}}
h1{{font-size:20px;margin:0 0 4px}} p.sub{{color:var(--muted);margin:0 0 12px;max-width:90ch}}
.bar{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 12px}}
select,input{{font:inherit;padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:#fff}}
.wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:#fff}}
table{{border-collapse:collapse;font-size:13px;min-width:1100px;width:100%}}
th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}
th{{position:sticky;top:0;background:#1f3864;color:#fff;font-weight:600}}
tr.key{{background:var(--key)}} td.num{{font-variant-numeric:tabular-nums;white-space:nowrap}}
button{{font:inherit;border:1px solid var(--acc);color:var(--acc);background:#fff;border-radius:6px;padding:2px 8px;cursor:pointer}}
#player{{position:sticky;top:0;z-index:2;background:var(--bg);padding:8px 0;display:none}}
#player video{{width:min(100%,900px);display:block}} #player .cap{{color:var(--muted);font-size:13px;margin-top:4px}}
.count{{color:var(--muted);font-size:13px}}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="sub">Every chance of the game, numbered in order. ★ = key action to review (missed pass, shot taken too early, excellent choice, turnover).
"Video" = position in the broadcast video of the game. Key actions with a ▶ button have a replay built from the tracking data (pause and seek available).</p>
<div id="player"><video id="vid" controls playsinline></video><div class="cap" id="cap"></div></div>
<div class="bar">
<label>Quarter <select id="fq"><option value="">all</option>{''.join(f'<option>{html.escape(q)}</option>' for q in quarters)}</select></label>
<label>Offense <select id="ft"><option value="">both teams</option>{''.join(f'<option>{html.escape(t)}</option>' for t in teams)}</select></label>
<label><input type="checkbox" id="fk"> key actions only</label>
<label>Search <input id="fs" placeholder="player, pick, switch, square…"></label>
<span class="count" id="cnt"></span></div>
<div class="wrap"><table><thead><tr>{''.join(f'<th>{html.escape(c)}</th>' for c in VISIBLE)}<th>Replay</th></tr></thead><tbody id="tb"></tbody></table></div>
<script>
const rows={records};
const cols={json.dumps(VISIBLE, ensure_ascii=False)};
const esc=s=>String(s).replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}})[c]);
function render(){{
  const q=fq.value,t=ft.value,k=fk.checked,s=fs.value.toLowerCase();
  const out=rows.filter(r=>(!q||r["Quarter"]===q)&&(!t||r["Offense"]===t)&&(!k||r["Key action"])&&
    (!s||cols.some(c=>String(r[c]).toLowerCase().includes(s))));
  tb.innerHTML=out.map(r=>`<tr class="${{r["Key action"]?"key":""}}">${{cols.map(c=>`<td class="${{["#","Clock","Minute","Video","Score","Points","Expected points"].includes(c)?"num":""}}">${{esc(r[c])}}</td>`).join("")}}<td>${{r.clip?`<button data-c="${{esc(r.clip)}}" data-n="${{r["#"]}}">▶ play ${{r["#"]}}</button>`:""}}</td></tr>`).join("");
  cnt.textContent=out.length+" chance(s)";
}}
tb.addEventListener("click",e=>{{const b=e.target.closest("button");if(!b)return;
  const r=rows.find(x=>String(x["#"])===b.dataset.n);
  vid.src=b.dataset.c;player.style.display="block";
  cap.textContent=`Chance ${{r["#"]}} · ${{r["Quarter"]}} ${{r["Clock"]}} · ${{r["Offense"]}} · ${{r["Outcome"]}} · ${{r["Verdict"]}}`;
  vid.play();window.scrollTo({{top:0,behavior:"smooth"}});}});
[fq,ft,fk,fs].forEach(el=>el.addEventListener("input",render));render();
</script></body></html>"""
    from .io import replace_with_retry
    tmp = path.with_name(f".{path.stem}.tmp.html")
    tmp.write_text(page, encoding="utf-8")
    return replace_with_retry(tmp, path)


def write_excel(idx, meta, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from .io import replace_with_retry
    wb = Workbook()
    ws = wb.active
    ws.title = "Index"
    ws["A1"] = f"{meta['home']} – {meta['away']} · video index of the game"
    ws["A1"].font = Font(name="Arial", bold=True, size=14, color="1F3864")
    ws["A2"] = ("★ = key action to review. \"Video\" = position in the broadcast video. "
                "Every column can be filtered.")
    ws["A2"].font = Font(name="Arial", italic=True, size=9, color="595959")
    widths = {"#": 5, "Quarter": 8, "Clock": 8, "Minute": 7, "Video": 9, "Score": 8, "Offense": 20,
              "Context": 14, "Offensive build-up": 34, "Defense": 22, "Defensive responses": 34, "Outcome": 34,
              "Player": 20, "Square": 6, "Points": 7, "Expected points": 9, "Verdict": 46, "Key action": 18}
    for j, col in enumerate(VISIBLE, 1):
        c = ws.cell(4, j, col)
        c.font, c.fill = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3864")
        c.alignment = Alignment(wrap_text=True, vertical="center")
        ws.column_dimensions[c.column_letter].width = widths.get(col, 12)
    key_fill = PatternFill("solid", fgColor="FFF4D6")
    for i, r in enumerate(idx[VISIBLE].itertuples(index=False), 5):
        for j, v in enumerate(r, 1):
            c = ws.cell(i, j, v.item() if hasattr(v, "item") else v)
            c.font = Font(name="Arial", size=10)
            c.alignment = Alignment(wrap_text=True, vertical="top")
            if idx["Key action"].iloc[i - 5]:
                c.fill = key_fill
    ws.auto_filter.ref = f"A4:{ws.cell(4, len(VISIBLE)).column_letter}{4 + len(idx)}"
    ws.freeze_panes = "B5"
    tmp = path.with_name(f".{path.stem}.tmp.xlsx")
    wb.save(tmp)
    return replace_with_retry(tmp, path)
