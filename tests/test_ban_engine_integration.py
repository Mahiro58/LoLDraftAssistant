import pytest
import numpy as np

from src.model_manager import ModelManager
from src.ban_engine import BanEngine


@pytest.fixture(scope="module")
def manager():

    return ModelManager()


@pytest.fixture(scope="module")
def engine(manager):

    return BanEngine(manager)


@pytest.fixture
def draft(manager):

    return manager.create_draft()


@pytest.fixture(scope="module")
def first_phase_recommendations(manager, engine):
    """
    Obliczamy rekomendacje tylko raz,
    aby nie uruchamiać wielokrotnie symulacji
    wszystkich dostępnych banów.
    """

    draft = manager.create_draft()

    return engine.recommend(
        draft,
        side="blue",
        top_k=200
    )


def test_first_ban_phase(engine, draft):

    assert engine.get_phase(draft) == 1


def test_recommendations_exist(
    first_phase_recommendations
):

    assert len(first_phase_recommendations) > 0


def test_recommendation_scores(
    first_phase_recommendations
):

    for item in first_phase_recommendations:

        assert 0 <= item["score"] <= 100


def test_recommendation_order(
    first_phase_recommendations
):

    scores = [
        item["score"]
        for item in first_phase_recommendations
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_unique_recommendations(
    first_phase_recommendations
):

    champions = [
        item["champion"]
        for item in first_phase_recommendations
    ]

    assert len(champions) == len(set(champions))


def test_recommendation_roles(
    first_phase_recommendations
):

    for item in first_phase_recommendations:

        assert len(item["candidate_roles"]) > 0


def test_recommendation_weights(
    first_phase_recommendations
):

    for item in first_phase_recommendations:

        assert np.isclose(
            sum(item["weights"].values()),
            1.0
        )


def test_recommendation_components(
    first_phase_recommendations
):

    for item in first_phase_recommendations:

        for value in item["components"].values():

            assert 0 <= value <= 1


def test_recommendation_explanations(
    first_phase_recommendations
):

    for item in first_phase_recommendations:

        assert len(item["reasons"]) > 0


def test_already_banned_champion(engine, draft):

    draft.apply_action("Orianna")

    candidates = engine.get_candidates(
        draft,
        side="red"
    )

    assert "Orianna" not in candidates


def test_invalid_turn(engine, draft):

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            side="red"
        )


def test_invalid_top_k(engine, draft):

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            side="blue",
            top_k=0
        )


def test_invalid_pick_phase(engine, draft):

    for _ in range(6):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            side="blue"
        )


def test_win_impact_does_not_modify_draft(
    manager,
    engine,
    draft
):

    before = draft.to_win_input().copy()

    probability = manager.predict_win(draft)["blue"]

    champion = draft.get_available_champions()[0]

    result = engine.calculate_win_impact(
        draft,
        side="blue",
        champion=champion,
        current_probability=probability
    )

    assert draft.to_win_input() == before

    assert draft.current_step == 0

    assert 0 <= result["score"] <= 1


def test_protected_plan_champions(engine, draft):

    class FakePlan:

        side = "blue"

        def get_planned_champions(self):

            return ["Orianna", "Jinx", "Lulu"]

    candidates = engine.get_candidates(
        draft,
        side="blue",
        plan=FakePlan()
    )

    assert "Orianna" not in candidates

    assert "Jinx" not in candidates

    assert "Lulu" not in candidates


def test_evaluate_protected_champion(engine, draft):

    class FakePlan:

        side = "blue"

        def get_planned_champions(self):

            return ["Orianna"]

    result = engine.evaluate_ban(
        draft,
        side="blue",
        champion="Orianna",
        plan=FakePlan()
    )

    assert result["legal"] is True

    assert result["recommended"] is False

    assert len(result["warnings"]) > 0


def test_evaluate_unavailable_champion(engine, draft):

    draft.apply_action("Orianna")

    result = engine.evaluate_ban(
        draft,
        side="red",
        champion="Orianna"
    )

    assert result["legal"] is False

    assert result["recommended"] is False


def prepare_second_ban_phase(draft):
    """
    Przygotowuje kontrolowany stan draftu.

    Blue:
        Gnar, Ahri, Wukong

    Red:
        Jinx, Lulu, Sion

    Druga faza banów zaczyna się ruchem Red.
    """

    actions = [
        # Pierwsza faza banów
        "Orianna",
        "Vi",
        "Rumble",
        "Ryze",
        "Nocturne",
        "Jarvan IV",

        # Pierwsza faza picków
        "Gnar",
        "Jinx",
        "Lulu",
        "Ahri",
        "Wukong",
        "Sion"
    ]

    for champion in actions:

        draft.apply_action(champion)

    return draft


def test_second_ban_phase(engine, draft):

    draft = prepare_second_ban_phase(draft)

    assert draft.current_step == 12

    assert engine.get_phase(draft) == 2

    assert draft.get_next_action()["side"] == "red"


def test_second_ban_phase_occupied_roles(engine, draft):

    draft = prepare_second_ban_phase(draft)

    candidates = engine.get_candidates(
        draft,
        side="red"
    )

    # Przeciwnik (Blue) posiada już:
    # Gnar - TOP
    # Ahri - MID
    # Wukong - JNG
    #
    # Bohaterowie wyłącznie na te pozycje
    # nie powinni być rekomendowani.

    assert "Azir" not in candidates

    # Blue nie ma jeszcze ADC ani supporta.

    assert "Nautilus" in candidates

    assert "Aphelios" in candidates


def test_second_phase_recommendations(engine, draft):

    draft = prepare_second_ban_phase(draft)

    before = draft.to_win_input().copy()

    recommendations = engine.recommend(
        draft,
        side="red",
        top_k=10
    )

    assert len(recommendations) == 10

    assert all(
        item["phase"] == 2
        for item in recommendations
    )

    assert all(
        item["champion"]
        not in draft.get_unavailable_champions()
        for item in recommendations
    )

    assert draft.to_win_input() == before

    assert draft.current_step == 12