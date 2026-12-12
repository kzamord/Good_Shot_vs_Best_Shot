"""Build-up before each shot: the named actions of the chance, in time order."""
import pandas as pd

from .data import load_table

# table -> (frame column, French label)
ACTIONS = {
    "passes": ("startFrame", "passe"),
    "picks": ("frame", "pick"),
    "handoffs": ("frame", "handoff"),
    "off_ball_screens": ("frame", "écran sans ballon"),
    "drives": ("startFrame", "drive"),
    "posts": ("startFrame", "poste bas"),
    "isolations": ("startFrame", "isolation"),
    "closeouts": ("startFrame", "closeout"),
}


def chance_actions(games=None):
    """Long table of every named action: chanceId, frame, action, detail."""
    parts = []
    for table, (fcol, label) in ACTIONS.items():
        t = load_table(table, games)
        if t.empty:
            continue
        detail = t["category"] if table == "drives" else pd.Series("", index=t.index)
        parts.append(pd.DataFrame({"gameId": t.gameId, "chanceId": t.chanceId, "frame": t[fcol],
                                   "action": label, "detail": detail.fillna(""), "eventId": t.id}))
    return pd.concat(parts, ignore_index=True).sort_values(["chanceId", "frame"])


SCREENS = ("pick", "écran sans ballon", "handoff")


def simplify(actions, merge_screens=True, drop_closeouts=True):
    """Coarser vocabulary: every screen (pick, off-ball screen, hand-off) becomes
    'écran', and defensive close-outs are dropped so patterns describe the offence."""
    a = actions.copy()
    if merge_screens:
        a["action"] = a.action.where(~a.action.isin(SCREENS), "écran")
    if drop_closeouts:
        a = a[a.action != "closeout"]
    return a


def _collapse(seq):
    """Merge consecutive repeats: passe, passe, pick -> passe, pick."""
    out = []
    for a in seq:
        if not out or out[-1] != a:
            out.append(a)
    return out


def shot_buildups(shots, actions, chances, last_n=3):
    """For each shot: full action list, last action, and a pattern of the last
    `last_n` distinct steps (e.g. 'pick → drive → passe → tir')."""
    a = actions.merge(shots[["id", "chanceId", "startFrame"]], on="chanceId")
    a = a[a.frame <= a.startFrame].sort_values(["id", "frame"])
    seqs = a.groupby("id").action.apply(list)

    ch = chances.set_index("id")
    rows = []
    for _, s in shots.iterrows():
        seq = _collapse(seqs.get(s.id, []))
        c = ch.loc[s.chanceId] if s.chanceId in ch.index else None
        context = ""
        if c is not None and bool(c.get("transition")):
            context = "transition"
        elif c is not None and c.get("startType") in ("FGORB", "FTORB") and not seq:
            context = "rebond offensif"
        steps = seq[-last_n:]
        if not steps:
            pattern = f"{context or 'tir direct'} → tir"
        else:
            pattern = " → ".join(([context] if context else []) + steps + ["tir"])
        rows.append({"id": s.id, "n_actions": len(seq), "last_action": seq[-1] if seq else (context or "aucune"),
                     "context": context or "attaque placée", "pattern": pattern, "sequence": seq})
    return pd.DataFrame(rows)


# --- defensive build-ups ---------------------------------------------------------
# What the defence did during a chance, in time order, labelled with the coverage
# SkillCorner detected (see the glossary in notebook 03).
DEF_ACTIONS = {
    "picks": ("frame", "pick", "bhrDefType"),
    "handoffs": ("frame", "handoff", "receiverDefType"),
    "off_ball_screens": ("frame", "écran sans ballon", "cutterDefType"),
    "closeouts": ("startFrame", "closeout", None),
}


def defensive_actions(games=None):
    parts = []
    for table, (fcol, label, cov) in DEF_ACTIONS.items():
        t = load_table(table, games)
        if t.empty:
            continue
        name = label if cov is None else label + " · " + t[cov].fillna("?").astype(str)
        parts.append(pd.DataFrame({"chanceId": t.chanceId, "frame": t[fcol], "action": name,
                                   "family": label, "coverage": "" if cov is None else t[cov].fillna("?")}))
    return pd.concat(parts, ignore_index=True).sort_values(["chanceId", "frame"])


def chance_outcomes(shots, ft_pct=None):
    """Per chance: points actually scored (field goals + free throws), expected points
    (SkillCorner shotQuality for field goals, free-throw attempts × league FT%),
    and how it ended (shot, turnover, foul…)."""
    ch = load_table("chances")
    ft = load_table("free_throws")
    ft_pct = ft.outcome.mean() if ft_pct is None else ft_pct
    s = shots.copy()
    s["fg_pts"] = s.outcome * s.value * ~s.fouled_miss
    s["fg_xpts"] = (s.shotQuality / 100 * s.value).where(~s.fouled_miss, 0).fillna(0)
    by = s.groupby("chanceId").agg(fg_pts=("fg_pts", "sum"), fg_xpts=("fg_xpts", "sum"), tirs=("id", "size"))
    fts = ft.groupby("chanceId").agg(ft_pts=("outcome", "sum"), ft_att=("outcome", "size"))
    out = ch.set_index("id")[["gameId", "offTeamId", "defTeamId", "outcome", "transition", "startType"]].join(by).join(fts)
    out = out.fillna({"fg_pts": 0, "fg_xpts": 0, "tirs": 0, "ft_pts": 0, "ft_att": 0})
    out["points"] = out.fg_pts + out.ft_pts
    out["points_attendus"] = out.fg_xpts + out.ft_att * ft_pct
    out["perte"] = out.outcome == "TO"
    return out


def defensive_buildups(def_actions, last_n=3):
    """Per chance: the last `last_n` distinct defensive actions, as a pattern string."""
    seq = def_actions.groupby("chanceId").action.apply(lambda a: _collapse(list(a)))
    return pd.DataFrame({"sequence": seq, "pattern": seq.map(lambda q: " → ".join(q[-last_n:]))})
