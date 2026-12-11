import pytest
import numpy as np

from src.composition_evaluator import CompositionEvaluator
from src.champion_statistics import ChampionStatistics
from src.draft_state import DraftState, EMPTY
from src.draft_plan import DraftPlan
from src.role_engine import RoleEngine


CHAMPION_ROLES = {
    "Gnar": ["top"],
    "Sion": ["top"],
    "Ornn": ["top"],
    "Wukong": ["jng"],
    "Lee Sin": ["jng"],
    "Vi": ["jng"],
    "Ahri": ["mid"],
    "Orianna": ["mid"],
    "Azir": ["mid"],
    "Jinx": ["bot"],
    "Ashe": ["bot"],
    "Ezreal": ["bot"],
    "Lulu": ["sup"],
    "Bard": ["sup"],
    "Nautilus": ["sup"],
    "Poppy": ["top", "jng", "sup"]
}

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


class FakeManager:
    """
    Kontrolowana imitacja ModelManagera.

    Pozwala testować logikę bez ładowania modeli ML.
    """

    def __init__(self):

        self.champions = list(CHAMPION_ROLES)

        self.role_engine = RoleEngine(
            CHAMPION_ROLES
        )

        self.champion_statistics = ChampionStatistics(
            statistics={
                "champion": {
                    "Gnar": (60, 100),
                    "Wukong": (40, 100),
                    "Lee Sin": (65, 100),

                    "Ahri": (2, 2)
                },

                "synergy": {
                    ("Jinx", "Lulu"): (70, 100),

                    ("Gnar", "Wukong"): (30, 100),

                    ("Ahri", "Jinx"): (2, 2)
                },

                "counter": {
                    ("Wukong", "Vi"): (30, 100),

                    ("Lee Sin", "Vi"): (70, 100),

                    ("Gnar", "Sion"): (60, 100)
                }
            },

            alpha=20,

            prior=0.5
        )

    def predict_win(self, draft):
        """
        Kontrolowana predykcja testowa.

        Lee Sin daje wyższą wartość wyłącznie
        w tym sztucznym modelu testowym.
        """

        probability = 0.5

        if "Lee Sin" in draft.get_team_picks("blue"):

            probability += 0.05

        if "Lee Sin" in draft.get_team_picks("red"):

            probability -= 0.05

        return {
            "blue": probability,

            "red": 1 - probability
        }

    def predict_role_aware_opponent_intent(
        self,
        draft,
        own_side,
        top_k=5,
        opponent_locked_roles=None
    ):
        """
        Tworzy kontrolowane predykcje pozycyjne.

        Każdy dostępny bohater danej pozycji otrzymuje
        jednakowe prawdopodobieństwo.
        """

        enemy_side = self.role_engine.get_opponent_side(
            own_side
        )

        enemy_picks = draft.get_team_picks(enemy_side)

        assignments = (
            self.role_engine.get_possible_assignments(
                enemy_picks,
                locked_roles=opponent_locked_roles
            )
        )

        if not assignments:

            return {
                "valid": False,

                "predictions": {}
            }

        allowed = self.role_engine.get_allowed_by_position(
            draft=draft,

            side=enemy_side,

            locked_roles=opponent_locked_roles
        )

        predictions = {}

        for position, candidates in allowed.items():

            candidates = sorted(candidates)

            if not candidates:

                predictions[position] = []

                continue

            probability = 1 / len(candidates)

            predictions[position] = [
                {
                    "champion": champion,

                    "probability": probability
                }

                for champion in candidates[:top_k]
            ]

        return {
            "valid": True,

            "predictions": predictions
        }


@pytest.fixture
def manager():

    return FakeManager()


@pytest.fixture
def evaluator(manager):

    return CompositionEvaluator(manager)


@pytest.fixture
def draft(manager):

    return DraftState(manager.champions)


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


# ==================================================
# WALIDACJA
# ==================================================

def test_valid_composition(evaluator):

    evaluator.validate_composition(
        BLUE_COMPOSITION
    )


def test_too_many_champions(evaluator):

    with pytest.raises(ValueError):

        evaluator.validate_composition(
            BLUE_COMPOSITION + ["Vi"]
        )


def test_duplicate_champion(evaluator):

    with pytest.raises(ValueError):

        evaluator.validate_composition(
            ["Jinx", "Jinx"]
        )


def test_unknown_champion(evaluator):

    with pytest.raises(ValueError):

        evaluator.validate_composition(
            ["Unknown"]
        )


def test_overlapping_compositions(evaluator, draft):

    with pytest.raises(ValueError):

        evaluator.create_hypothetical_draft(
            draft,

            blue_picks=["Jinx"],

            red_picks=["Jinx"]
        )


def test_banned_champion(evaluator, draft):

    draft.apply_action("Jinx")

    with pytest.raises(ValueError):

        evaluator.create_hypothetical_draft(
            draft,

            blue_picks=["Jinx"],

            red_picks=[]
        )


# ==================================================
# HIPOTETYCZNY DRAFT
# ==================================================

def test_hypothetical_composition(evaluator, draft):

    simulated = evaluator.create_hypothetical_draft(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert simulated.get_team_picks(
        "blue"
    ) == BLUE_COMPOSITION

    assert simulated.get_team_picks(
        "red"
    ) == RED_COMPOSITION

    assert simulated.current_step == 10


def test_hypothetical_does_not_modify_draft(
    evaluator,
    draft
):

    before = draft.to_win_input().copy()

    evaluator.create_hypothetical_draft(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert draft.to_win_input() == before

    assert draft.current_step == 0

    assert draft.history == []


def test_preserve_bans(evaluator, draft):

    draft.apply_action("Poppy")

    simulated = evaluator.create_hypothetical_draft(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert simulated.get_team_bans(
        "blue"
    ) == ["Poppy"]

    assert simulated.current_step == 11


def test_no_fake_bans(evaluator, draft):

    simulated = evaluator.create_hypothetical_draft(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    for side in ["blue", "red"]:

        for number in range(1, 6):

            assert simulated.state[
                f"{side}_ban{number}"
            ] == EMPTY


def test_preserve_first_pick(evaluator, manager):

    draft = DraftState(
        manager.champions,

        blue_first_pick=False
    )

    simulated = evaluator.create_hypothetical_draft(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert simulated.blue_first_pick is False


def test_preserve_actual_picks(evaluator, draft):

    for champion in [
        "Ornn",
        "Poppy",
        "Ahri",
        "Ezreal",
        "Bard",
        "Lee Sin"
    ]:

        draft.apply_action(champion)

    draft.apply_action("Gnar")

    simulated = evaluator.create_hypothetical_draft(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert simulated.get_team_picks("blue")[0] == "Gnar"


def test_reject_removed_actual_pick(evaluator, draft):

    for champion in [
        "Ornn",
        "Poppy",
        "Ahri",
        "Ezreal",
        "Bard",
        "Lee Sin"
    ]:

        draft.apply_action(champion)

    draft.apply_action("Gnar")

    with pytest.raises(ValueError):

        evaluator.create_hypothetical_draft(
            draft,

            blue_picks=["Wukong"],

            red_picks=[]
        )


# ==================================================
# STATYSTYKI
# ==================================================

def test_champion_statistics(evaluator):

    result = evaluator.analyze_champions(
        ["Gnar", "Wukong"]
    )

    assert len(result["champions"]) == 2

    assert result["champions"][0]["champion"] == "Gnar"

    assert np.isclose(
        result["average_win_rate"],
        0.5
    )


def test_empty_champion_statistics(evaluator):

    result = evaluator.analyze_champions([])

    assert result["average_win_rate"] == 0.5

    assert result["average_samples"] == 0


def test_synergy_pair_count(evaluator):

    result = evaluator.analyze_synergies(
        BLUE_COMPOSITION
    )

    assert result["pair_count"] == 10


def test_positive_synergy(evaluator):

    result = evaluator.analyze_synergies(
        BLUE_COMPOSITION
    )

    assert result["best"][0][
        "champion_1"
    ] == "Jinx"

    assert result["best"][0][
        "champion_2"
    ] == "Lulu"


def test_negative_synergy(evaluator):

    result = evaluator.analyze_synergies(
        BLUE_COMPOSITION
    )

    assert result["worst"][0][
        "champion_1"
    ] == "Gnar"


def test_synergy_minimum_samples(evaluator):

    result = evaluator.analyze_synergies(
        ["Ahri", "Jinx"]
    )

    assert result["pair_count"] == 1

    assert result["reliable_pair_count"] == 0

    assert result["best"] == []


def test_empty_synergies(evaluator):

    result = evaluator.analyze_synergies(
        []
    )

    assert result["average_win_rate"] == 0.5

    assert result["pair_count"] == 0


def test_counter_pair_count(evaluator):

    result = evaluator.analyze_counters(
        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert result["pair_count"] == 25


def test_counter_advantage(evaluator):

    result = evaluator.analyze_counters(
        ["Lee Sin"],

        ["Vi"]
    )

    assert result["average_win_rate"] > 0.5

    assert len(result["advantages"]) == 1


def test_counter_threat(evaluator):

    result = evaluator.analyze_counters(
        ["Wukong"],

        ["Vi"]
    )

    assert result["average_win_rate"] < 0.5

    assert len(result["threats"]) == 1


def test_counter_direction(evaluator):

    better = evaluator.analyze_counters(
        ["Lee Sin"],

        ["Vi"]
    )

    worse = evaluator.analyze_counters(
        ["Wukong"],

        ["Vi"]
    )

    assert better["average_win_rate"] > (
        worse["average_win_rate"]
    )


# ==================================================
# OCENA KOMPOZYCJI
# ==================================================

def test_empty_draft_evaluation(evaluator, draft):

    result = evaluator.evaluate_current(draft)

    assert result["blue_win_probability"] == 0.5

    assert result["red_win_probability"] == 0.5

    assert not result["hypothetical"]

    assert not result["both_complete"]


def test_complete_composition(evaluator, draft):

    result = evaluator.evaluate_composition(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert result["hypothetical"]

    assert result["both_complete"]

    assert result["roles_valid"]


def test_invalid_roles(evaluator, draft):

    result = evaluator.evaluate_composition(
        draft,

        blue_picks=["Gnar", "Sion"],

        red_picks=[]
    )

    assert not result["roles_valid"]


def test_probabilities_sum(evaluator, draft):

    result = evaluator.evaluate_composition(
        draft,

        BLUE_COMPOSITION,

        RED_COMPOSITION
    )

    assert np.isclose(
        result["blue_win_probability"]
        + result["red_win_probability"],

        1.0
    )


# ==================================================
# DRAFT PLAN
# ==================================================

def test_plan_composition(evaluator, draft, plan):

    composition = evaluator.get_plan_composition(
        draft,

        plan
    )

    assert set(composition) == set(
        BLUE_COMPOSITION
    )


def test_plan_roles(evaluator, plan):

    roles = evaluator.get_plan_roles(plan)

    assert roles["Gnar"] == "top"

    assert roles["Wukong"] == "jng"

    assert roles["Jinx"] == "bot"


def test_banned_plan_champion(evaluator, draft, plan):

    draft.apply_action("Gnar")

    with pytest.raises(ValueError):

        evaluator.get_plan_composition(
            draft,

            plan
        )


# ==================================================
# SCENARIUSZE
# ==================================================

def test_generate_scenarios(evaluator, draft):

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue",

        scenario_count=5
    )

    assert 0 < len(scenarios) <= 5


def test_complete_scenarios(evaluator, draft):

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue"
    )

    for scenario in scenarios:

        assert len(scenario["picks"]) == 5

        assert len(scenario["roles"]) == 5

        assert scenario["predicted_count"] == 5


def test_scenario_no_duplicates(evaluator, draft):

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue"
    )

    for scenario in scenarios:

        assert len(
            set(scenario["picks"])
        ) == 5


def test_unique_scenarios(evaluator, draft):

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue"
    )

    keys = [
        tuple(sorted(scenario["picks"]))

        for scenario in scenarios
    ]

    assert len(keys) == len(set(keys))


def test_reserved_champions(evaluator, draft):

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue",

        reserved_champions=BLUE_COMPOSITION
    )

    assert len(scenarios) > 0

    for scenario in scenarios:

        assert not (
            set(scenario["picks"])
            & set(BLUE_COMPOSITION)
        )


def test_scenario_banned_champions(evaluator, draft):

    draft.apply_action("Sion")

    scenarios = evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue"
    )

    assert len(scenarios) > 0

    for scenario in scenarios:

        assert "Sion" not in scenario["picks"]


def test_invalid_scenario_count(evaluator, draft):

    with pytest.raises(ValueError):

        evaluator.generate_opponent_scenarios(
            draft,

            own_side="blue",

            scenario_count=0
        )


def test_invalid_beam_width(evaluator, draft):

    with pytest.raises(ValueError):

        evaluator.generate_opponent_scenarios(
            draft,

            own_side="blue",

            scenario_count=5,

            beam_width=2
        )


def test_scenario_generation_no_mutation(
    evaluator,
    draft
):

    before = draft.to_win_input().copy()

    evaluator.generate_opponent_scenarios(
        draft,

        own_side="blue"
    )

    assert draft.to_win_input() == before


# ==================================================
# OCENA PLANU
# ==================================================

def test_evaluate_plan(evaluator, draft, plan):

    result = evaluator.evaluate_plan(
        draft,

        plan
    )

    assert result["side"] == "blue"

    assert result["complete"]

    assert len(result["scenarios"]) > 0


def test_plan_summary(evaluator, draft, plan):

    result = evaluator.evaluate_plan(
        draft,

        plan
    )

    summary = result["summary"]

    assert (
        summary["minimum_win_probability"]

        <= summary["average_win_probability"]

        <= summary["maximum_win_probability"]
    )


def test_plan_no_mutation(evaluator, draft, plan):

    draft_before = draft.to_win_input().copy()

    plan_before = plan.get_plan().copy()

    evaluator.evaluate_plan(
        draft,

        plan
    )

    assert draft.to_win_input() == draft_before

    assert plan.get_plan() == plan_before


# ==================================================
# PORÓWNYWANIE KOMPOZYCJI
# ==================================================

def test_compare_compositions(evaluator, draft):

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

    assert np.isclose(
        result["win_difference_pp"],
        5.0
    )

    assert result["removed_champions"] == [
        "Wukong"
    ]

    assert result["added_champions"] == [
        "Lee Sin"
    ]

    assert result["counter_difference_pp"] > 0


def test_compare_identical_compositions(
    evaluator,
    draft
):

    result = evaluator.compare_compositions(
        draft,

        side="blue",

        composition_a=BLUE_COMPOSITION,

        composition_b=BLUE_COMPOSITION,

        opponent_picks=RED_COMPOSITION
    )

    assert result["win_difference_pp"] == 0.0

    assert result["synergy_difference_pp"] == 0.0

    assert result["counter_difference_pp"] == 0.0


def test_compare_different_sizes(evaluator, draft):

    with pytest.raises(ValueError):

        evaluator.compare_compositions(
            draft,

            side="blue",

            composition_a=BLUE_COMPOSITION,

            composition_b=["Gnar"],

            opponent_picks=RED_COMPOSITION
        )