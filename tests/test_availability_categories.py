from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import Base
from app.injuries import team_availability_report
from app.models import Player, Team


def test_availability_report_separates_status_categories():
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine, future=True)()
    try:
        team = Team(name="Example FC", league="Premier League", is_active=True)
        db.add(team)
        db.flush()
        db.add_all([
            Player(name="Injured Player", team_id=team.id, status="i", importance_weight=0.8),
            Player(name="Suspended Player", team_id=team.id, status="s", importance_weight=0.6),
            Player(name="Unavailable Player", team_id=team.id, status="u", importance_weight=0.5),
            Player(name="Doubtful Player", team_id=team.id, status="d", chance_of_playing=30, importance_weight=0.4),
            Player(name="Available Player", team_id=team.id, status="a", importance_weight=1.0),
        ])
        db.commit()

        report = team_availability_report(db, team.id)

        assert [row["player"] for row in report["injuries"]] == ["Injured Player"]
        assert [row["player"] for row in report["suspensions"]] == ["Suspended Player"]
        assert [row["player"] for row in report["unavailable"]] == ["Unavailable Player"]
        assert [row["player"] for row in report["doubtful"]] == ["Doubtful Player"]
        assert report["count"] == 4
        assert report["elo_penalty"] > 0
    finally:
        db.close()
        engine.dispose()
