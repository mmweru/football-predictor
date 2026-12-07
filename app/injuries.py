"""
Injuries + player importance.

HOW INJURIES ENTER A PREDICTION
  Historical injury records only exist for the Premier League and only recently, so injuries are NOT a trained model
  feature by default (a feature that is empty for 95% of training rows can't be learned). Instead they act at
  prediction time as an Elo penalty:  each unavailable player lowers his team's rating by
  importance x ELO_PER_IMPORTANCE points (capped), BEFORE the model sees the match. ELO_PER_IMPORTANCE is an
  ASSUMPTION (default 18, i.e. a star striker ~ -18 Elo, a whole spine missing ~ -60..-80); tune it once you have
  accumulated injury history (every `sync_data` run stores a snapshot, so after a season you can train with
  `--use-injuries` and measure it properly).
"""

from __future__ import annotations

import datetime as dt
from typing import Callable, Dict, List, Tuple, cast

import numpy as np
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.models import Injury, Player

ELO_PER_IMPORTANCE = 18.0
MAX_ELO_PENALTY = 90.0
INJURY_STATUSES = {"i"}
SUSPENSION_STATUSES = {"s"}
UNAVAILABLE_STATUSES = {"u"}
DOUBTFUL_STATUSES = {"d"}
UNAVAILABLE_ALL_STATUSES = INJURY_STATUSES | SUSPENSION_STATUSES | UNAVAILABLE_STATUSES


def compute_importance(minutes: float, xg: float, xa: float, team_total_xgxa: float, team_max_minutes: float) -> float:
    """0..1. A regular starter who creates ~20% of the team's attacking output = 1.0; a regular non-scorer ~0.4; a bench player ~0."""
    share = ((xg or 0) + (xa or 0)) / team_total_xgxa if team_total_xgxa > 0 else 0.0
    attack = min(1.0, share / 0.20)
    regular = min(1.0, (minutes or 0) / (0.85 * team_max_minutes)) if team_max_minutes > 0 else 0.0
    return round(regular * (0.4 + 0.6 * attack), 3)


def availability_factor(status: str, chance: int | None) -> float:
    """How out a player is: 1 = definitely out, 0 = available, a partial value for doubt."""
    if status in UNAVAILABLE_ALL_STATUSES:
        return 1.0
    if status in DOUBTFUL_STATUSES:
        return 1.0 - (chance if chance is not None else 50) / 100.0
    return 0.0


STATUS_LABELS = {
    "i": "Injury",
    "s": "Suspension",
    "u": "Unavailable",
    "d": "Doubtful",
    "a": "Available",
}


def team_availability_report(db: Session, team_id: int) -> Dict[str, object]:
    """Separate player availability categories while retaining one Elo penalty for the prediction adjustment."""
    players = db.query(Player).filter(Player.team_id == team_id).all()
    categories: Dict[str, List[dict]] = {
        "injuries": [],
        "suspensions": [],
        "unavailable": [],
        "doubtful": [],
    }
    penalty = 0.0

    for player in players:
        status = player.status or "a"
        factor = availability_factor(status, player.chance_of_playing)
        if factor <= 0:
            continue
        impact = factor * (player.importance_weight or 0.0)
        penalty += impact * ELO_PER_IMPORTANCE
        item = {
            "player": player.name,
            "position": player.position,
            "status": status,
            "status_label": STATUS_LABELS.get(status, status),
            "chance_of_playing": player.chance_of_playing,
            "news": player.news,
            "importance": player.importance_weight,
            "impact": round(impact, 3),
        }
        if status in INJURY_STATUSES:
            categories["injuries"].append(cast(Dict[str, object], item))
        elif status in SUSPENSION_STATUSES:
            categories["suspensions"].append(cast(Dict[str, object], item))
        elif status in UNAVAILABLE_STATUSES:
            categories["unavailable"].append(cast(Dict[str, object], item))
        elif status in DOUBTFUL_STATUSES:
            categories["doubtful"].append(cast(Dict[str, object], item))

    for rows in categories.values():
        rows.sort(key=lambda row: -row["impact"])

    return {
        "count": sum(len(rows) for rows in categories.values()),
        "importance_sum": round(sum(row["impact"] for rows in categories.values() for row in rows), 3),
        "elo_penalty": round(min(penalty, MAX_ELO_PENALTY), 1),
        "has_data": bool(players),
        **categories,
    }


def team_injury_report(db: Session, team_id: int) -> Dict[str, object]:
    """Backward-compatible injury-only report; non-injury statuses are in team_availability_report."""
    report = team_availability_report(db, team_id)
    injuries = cast(List[dict], report["injuries"])
    return {
        "count": len(injuries),
        "importance_sum": round(sum(row["impact"] for row in injuries), 3),
        "elo_penalty": report["elo_penalty"],
        "players": injuries,
        "has_data": report["has_data"],
    }


def make_injury_lookup(db: Session) -> Callable[[int, dt.date], Tuple[float, float]]:
    """For TRAINING with --use-injuries: f(team_id, date) -> (count, importance) from stored Injury rows; NaN if that team has none."""
    rows = db.query(Injury, Player).join(Player, Player.id == Injury.player_id).all()
    by_team: Dict[int, List[Tuple[dt.date, dt.date | None, float]]] = {}
    for inj, pl in rows:
        by_team.setdefault(pl.team_id, []).append((inj.date_out, inj.date_back, pl.importance_weight or 0.0))

    def lookup(team_id: int, d: dt.date) -> Tuple[float, float]:
        recs = by_team.get(team_id)
        if not recs:
            return (np.nan, np.nan)
        act = [imp for out, back, imp in recs if out <= d and (back is None or back >= d)]
        return (float(len(act)), float(sum(act)))

    return lookup


def add_manual_injury(db: Session, team_id: int, player_name: str, importance: float = 0.5,
                      reason: str | None = None, date_out: dt.date | None = None, date_back: dt.date | None = None) -> Injury:
    """Lets you record injuries for leagues with no free injury feed (Championship / League One / League Two)."""
    player = db.query(Player).filter_by(team_id=team_id, name=player_name).one_or_none()
    if player is None:
        player = Player(name=player_name, team_id=team_id, importance_weight=max(0.0, min(1.0, importance)))
        db.add(player)
        db.flush()
    player.status = "i"
    player.chance_of_playing = 0
    player.news = reason
    inj = Injury(player_id=player.id, date_out=date_out or dt.date.today(), date_back=date_back, reason=reason, source="manual")
    db.add(inj)
    db.commit()
    return inj
