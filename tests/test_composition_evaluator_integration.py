import pytest
import numpy as np

from src.model_manager import ModelManager
from src.composition_evaluator import CompositionEvaluator
from src.draft_plan import DraftPlan


BLUE_COMPOSITION = [
    "Gnar",
    "Wukong",
    "Orianna",
    "Jinx",
    "Lulu"
]

RED_COMPOSITION = [
    "Sion",
    "Vi",
    "Azir",
    "Ashe",
    "Nautilus"
]


@pytest.fixture(scope="module")
def manager():

    return ModelManager()


@pytest.fixture(scope="module")
def evaluator(manager):

    return CompositionEvaluator(manager)


@pytest.fixture
def draft(manager):

    return manager.create_draft()


@pytest.fixture
def plan(manager):

    plan = DraftPlan(
        role_engine=manager.role_engine,

        side="blue"
    )

    plan.set_champion("top", "Gnar")

    plan.set_champion("jng", "Wukong")

    plan.set_champion("mid", "Orianna")

    plan.set_champion("bot", "Jinx")

    plan.set_champion("sup", "Lulu")

    return plan


@pytest.fixture(scope="module")
def plan_evaluation(manager, evaluator):
    """
    Wynik oceny planu obliczamy tylko raz,
    aby nie powtarzać tych samych predykcji.
    """

    draft = manager.create_draft()

    plan = DraftPlan(
        role_engine=manager.role_engine,

        side="blue"
    )

    for position, champion in zip(
        ["top", "jng", "mid", "bot", "sup"],

        BLUE_COMPOSITION
    ):

        plan.set_champion(
            position,

            champion
        )

    return evaluator.evaluate_plan(
        draft,

        plan,

        scenario_count=5
    )


def test_current_prediction_consistency(
    manager,
    evaluator,
    draft
):
    """
    Ocena aktualnego draftu musi być zgodna
    z bezpośrednią predykcją ModelManagera.
    """

    expected = manager.predict_win(draft)

    result = evaluator.evaluate_current(draft)

    assert np.isclose(
        result["blue_win_probability"],

        expected["blue"]
    )

    assert np.isclose(
        result["red_win_probability"],

        expected["red"]
    )


def test_complete_composition(evaluator, draft):

    result = evaluator.evaluate_composition(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert result["roles_valid"]

    assert result["both_complete"]

    assert result["hypothetical"]


def test_composition_probabilities(evaluator, draft):

    result = evaluator.evaluate_composition(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert 0 <= result["blue_win_probability"] <= 1

    assert 0 <= result["red_win_probability"] <= 1

    assert np.isclose(
        result["blue_win_probability"]

        + result["red_win_probability"],

        1.0
    )


def test_real_champion_statistics(evaluator):

    result = evaluator.analyze_champions(
        BLUE_COMPOSITION
    )

    for record in result["champions"]:

        assert record["games"] > 0

        assert 0 <= record["win_rate"] <= 1


def test_real_synergy_statistics(evaluator):

    result = evaluator.analyze_synergies(
        BLUE_COMPOSITION
    )

    assert result["pair_count"] == 10

    assert 0 <= result["average_win_rate"] <= 1


def test_real_counter_statistics(evaluator):

    result = evaluator.analyze_counters(
        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert result["pair_count"] == 25

    assert 0 <= result["average_win_rate"] <= 1


def test_plan_evaluation(plan_evaluation):

    assert plan_evaluation["complete"]

    assert plan_evaluation["side"] == "blue"

    assert len(plan_evaluation["scenarios"]) > 0


def test_plan_scenario_count(plan_evaluation):

    assert 1 <= len(
        plan_evaluation["scenarios"]
    ) <= 5


def test_plan_scenario_roles(plan_evaluation):

    for scenario in plan_evaluation["scenarios"]:

        assert len(scenario["opponent_roles"]) == 5

        assert len(scenario["opponent_picks"]) == 5


def test_plan_protected_champions(plan_evaluation):

    own_picks = set(
        plan_evaluation["planned_picks"]
    )

    for scenario in plan_evaluation["scenarios"]:

        assert not (
            own_picks
            & set(scenario["opponent_picks"])
        )


def test_plan_scenario_probabilities(plan_evaluation):

    for scenario in plan_evaluation["scenarios"]:

        assert 0 <= scenario[
            "win_probability"
        ] <= 1


def test_plan_summary(plan_evaluation):

    summary = plan_evaluation["summary"]

    assert (
        summary["minimum_win_probability"]

        <= summary["average_win_probability"]

        <= summary["maximum_win_probability"]
    )


def test_alternative_composition(evaluator, draft):

    alternative = [
        "Gnar",
        "Lee Sin",
        "Orianna",
        "Jinx",
        "Lulu"
    ]

    result = evaluator.compare_compositions(
        draft,

        side="blue",

        composition_a=BLUE_COMPOSITION,

        composition_b=alternative,

        opponent_picks=RED_COMPOSITION
    )

    assert result["removed_champions"] == [
        "Wukong"
    ]

    assert result["added_champions"] == [
        "Lee Sin"
    ]

    # Nie zakładamy, że Lee Sin musi być lepszy.
    # Rzeczywisty wynik zależy od wytrenowanego modelu.
    assert -100 <= result["win_difference_pp"] <= 100


def test_scenario_preserves_actual_enemy_picks(
    evaluator,
    draft
):

    actions = [
        # Bany
        "Rumble",
        "Ryze",
        "Nocturne",
        "Jarvan IV",
        "Akali",
        "Jayce",

        # Blue TOP
        "Gnar",

        # Red ADC i support
        "Ashe",
        "Nautilus",

        # Blue JNG i MID
        "Wukong",
        "Orianna",

        # Red MID
        "Azir"
    ]

    for champion in actions:

        draft.apply_action(champion)

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue",

        scenario_count=5
    )

    assert len(scenarios) > 0

    actual_picks = set(
        draft.get_team_picks("red")
    )

    own_picks = set(
        draft.get_team_picks("blue")
    )

    banned = set(
        draft.get_team_bans("blue")
        + draft.get_team_bans("red")
    )

    for scenario in scenarios:

        picks = set(scenario["picks"])

        assert actual_picks.issubset(picks)

        assert not (picks & own_picks)

        assert not (picks & banned)

        assert len(picks) == 5


def test_full_draft_consistency(
    manager,
    evaluator,
    draft
):

    actions = [
        # Pierwsza faza banów
        "Rumble",
        "Ryze",
        "Nocturne",
        "Jarvan IV",
        "Akali",
        "Jayce",

        # Pierwsza faza picków
        "Gnar",
        "Ashe",
        "Nautilus",
        "Wukong",
        "Orianna",
        "Azir",

        # Druga faza banów
        "Poppy",
        "Ezreal",
        "Bard",
        "Lee Sin",

        # Druga faza picków
        "Vi",
        "Jinx",
        "Lulu",
        "Sion"
    ]

    for champion in actions:

        draft.apply_action(champion)

    before = draft.to_win_input().copy()

    expected = manager.predict_win(draft)

    result = evaluator.evaluate_current(draft)

    assert draft.is_finished()

    assert result["both_complete"]

    assert not result["hypothetical"]

    assert np.isclose(
        result["blue_win_probability"],

        expected["blue"]
    )

    assert draft.to_win_input() == before