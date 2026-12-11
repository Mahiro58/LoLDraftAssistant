import pytest
import numpy as np

from src.ban_engine import BanEngine
from src.champion_statistics import ChampionStatistics


@pytest.fixture
def engine():
    """
    Prosty silnik testowy bez konieczności
    ładowania wytrenowanych modeli ML.
    """

    class FakeManager:

        champions = [
            "Jinx",
            "Lulu",
            "Lee Sin",
            "Wukong",
            "Ahri",
            "Gnar"
        ]

        role_engine = None

        champion_statistics = ChampionStatistics(
            statistics={
                "champion": {
                    "Lee Sin": (60, 100),
                    "Wukong": (40, 100)
                },

                "synergy": {
                    ("Jinx", "Lulu"): (70, 100)
                },

                "counter": {
                    ("Lee Sin", "Wukong"): (75, 100),
                    ("Wukong", "Lee Sin"): (25, 100)
                }
            },
            alpha=20,
            prior=0.5
        )

    return BanEngine(FakeManager())


def test_clamp_minimum(engine):

    assert engine.clamp(-1) == 0.0


def test_clamp_maximum(engine):

    assert engine.clamp(2) == 1.0


def test_clamp_middle(engine):

    assert engine.clamp(0.5) == 0.5


@pytest.mark.parametrize(
    "side, expected",
    [
        ("blue", "red"),
        ("red", "blue")
    ]
)
def test_opponent_side(engine, side, expected):

    assert engine.get_opponent_side(side) == expected


def test_invalid_side(engine):

    with pytest.raises(ValueError):

        engine.get_opponent_side("green")


def test_first_phase_weights(engine):

    weights = engine.get_weights(
        phase=1,
        has_picked_champions=False,
        has_planned_champions=True,
        has_enemy_champions=False
    )

    assert np.isclose(sum(weights.values()), 1.0)

    assert weights["planned_threat"] == 0.40

    assert weights["picked_threat"] == 0.0

    assert weights["enemy_synergy"] == 0.0


def test_second_phase_weights(engine):

    weights = engine.get_weights(
        phase=2,
        has_picked_champions=True,
        has_planned_champions=True,
        has_enemy_champions=True
    )

    assert np.isclose(sum(weights.values()), 1.0)

    assert weights["intent"] == 0.25

    assert weights["picked_threat"] == 0.25

    assert weights["enemy_synergy"] == 0.15


def test_weights_without_plan(engine):

    weights = engine.get_weights(
        phase=1,
        has_picked_champions=False,
        has_planned_champions=False,
        has_enemy_champions=False
    )

    assert np.isclose(sum(weights.values()), 1.0)

    assert weights["planned_threat"] == 0.0

    assert weights["intent"] > 0.30

    assert weights["champion_strength"] > 0.25


def test_weights_without_intent(engine):

    weights = engine.get_weights(
        phase=1,
        has_picked_champions=False,
        has_planned_champions=True,
        has_enemy_champions=False,
        has_intent=False
    )

    assert weights["intent"] == 0.0

    assert np.isclose(sum(weights.values()), 1.0)


def test_invalid_phase(engine):

    with pytest.raises(ValueError):

        engine.get_weights(
            phase=3,
            has_picked_champions=False,
            has_planned_champions=False,
            has_enemy_champions=False
        )


def test_intent_maximum(engine):

    information = {
        "Lee Sin": {
            "max_probability": 0.2
        }
    }

    score = engine.calculate_intent_score(
        "Lee Sin",
        information,
        maximum_probability=0.2
    )

    assert score == 1.0


def test_intent_relative_score(engine):

    information = {
        "Lee Sin": {
            "max_probability": 0.1
        }
    }

    score = engine.calculate_intent_score(
        "Lee Sin",
        information,
        maximum_probability=0.2
    )

    assert np.isclose(score, 0.5)


def test_unknown_intent(engine):

    score = engine.calculate_intent_score(
        "Ahri",
        {},
        maximum_probability=0.2
    )

    assert score == 0.5


def test_missing_intent_predictions(engine):

    score = engine.calculate_intent_score(
        "Ahri",
        {},
        maximum_probability=0.0
    )

    assert score == 0.5


def test_counter_direction(engine):
    """
    Sprawdzamy prawidłowy kierunek counter picku.

    Lee Sin jest zagrożeniem dla Wukonga,
    ale odwrotny matchup ma inną ocenę.
    """

    lee_sin = engine.calculate_threat(
        "Lee Sin",
        ["Wukong"]
    )

    wukong = engine.calculate_threat(
        "Wukong",
        ["Lee Sin"]
    )

    assert lee_sin["score"] > 0.5

    assert wukong["score"] < 0.5

    assert lee_sin["score"] > wukong["score"]


def test_threat_samples(engine):

    result = engine.calculate_threat(
        "Lee Sin",
        ["Wukong"]
    )

    assert result["average_samples"] == 100

    assert len(result["matchups"]) == 1


def test_empty_threat(engine):

    result = engine.calculate_threat(
        "Lee Sin",
        []
    )

    assert result["score"] == 0.5

    assert result["average_samples"] == 0

    assert result["matchups"] == []


def test_unknown_matchup(engine):

    result = engine.calculate_threat(
        "Lee Sin",
        ["Ahri"]
    )

    assert result["score"] == 0.5

    assert result["average_samples"] == 0


def test_enemy_synergy(engine):

    result = engine.calculate_enemy_synergy(
        "Lulu",
        ["Jinx"]
    )

    assert result["score"] > 0.5

    assert result["average_samples"] == 100


def test_empty_enemy_synergy(engine):

    result = engine.calculate_enemy_synergy(
        "Lulu",
        []
    )

    assert result["score"] == 0.5


def test_own_synergy(engine):

    result = engine.calculate_own_synergy(
        "Lulu",
        ["Jinx"]
    )

    assert result["score"] > 0.5

    assert result["average_samples"] == 100


def test_champion_strength(engine):

    result = engine.calculate_champion_strength(
        "Lee Sin"
    )

    assert result["score"] > 0.5

    assert result["games"] == 100


def test_unknown_champion_strength(engine):

    result = engine.calculate_champion_strength(
        "Ahri"
    )

    assert result["score"] == 0.5

    assert result["games"] == 0


def test_weighted_score(engine):

    components = {
        "intent": 0.8,
        "planned_threat": 0.6
    }

    weights = {
        "intent": 0.5,
        "planned_threat": 0.5
    }

    score = engine.calculate_score(
        components,
        weights
    )

    assert np.isclose(score, 70.0)


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.0, 0.0),
        (0.5, 50.0),
        (1.0, 100.0)
    ]
)
def test_score_range(engine, value, expected):

    score = engine.calculate_score(
        {"intent": value},
        {"intent": 1.0}
    )

    assert np.isclose(score, expected)


def test_no_protected_champions(engine):

    assert engine.get_protected_champions() == set()


def test_protected_champions(engine):

    class FakePlan:

        def get_planned_champions(self):

            return ["Jinx", "Lulu"]

    protected = engine.get_protected_champions(
        FakePlan()
    )

    assert protected == {"Jinx", "Lulu"}