import pytest

from src.draft_state import DraftState
from src.role_engine import RoleEngine
from src.draft_plan import DraftPlan
from src.champion_statistics import ChampionStatistics
from src.pick_engine import PickEngine


class FakeModelManager:
    """
    Uproszczony ModelManager wykorzystywany
    do testowania logiki rekomendacji.

    Zwraca kontrolowane wyniki zamiast wykonywać
    rzeczywiste predykcje modeli ML.
    """

    def __init__(self):

        self.role_engine = RoleEngine({
            "Gnar": ["top"],
            "Garen": ["top"],
            "Darius": ["top"],
            "Rumble": ["top"],
            "Teemo": ["top"],
            "Vi": ["jng"],
            "Wukong": ["top", "jng"],
            "Poppy": ["top", "jng", "sup"],
            "Ahri": ["mid"],
            "Orianna": ["mid"],
            "Syndra": ["mid"],
            "Jinx": ["bot"],
            "Caitlyn": ["bot"],
            "Nautilus": ["sup"],
            "Leona": ["sup"],
            "Lux": ["mid", "sup"],
            "Zed": ["mid"],
            "Yasuo": ["mid", "bot"]
        })

        self.champions = list(
            self.role_engine.champion_roles
        )

        self.champion_statistics = ChampionStatistics({
            "champion": {
                "Ahri": (60, 100),
                "Orianna": (45, 100),
                "Vi": (55, 100),
                "Gnar": (52, 100)
            },

            "synergy": {
                ("Ahri", "Vi"): (65, 100),
                ("Gnar", "Vi"): (55, 100),
                ("Orianna", "Vi"): (40, 100)
            },

            "counter": {
                ("Ahri", "Zed"): (60, 100),
                ("Orianna", "Zed"): (40, 100)
            }
        })

    def predict_pick(self, draft, top_k=10):
        """
        Zwraca kontrolowany rozkład prawdopodobieństw.
        """

        available = draft.get_available_champions()

        weights = {
            champion: 1.0
            for champion in available
        }

        if "Ahri" in weights:
            weights["Ahri"] = 5.0

        if "Orianna" in weights:
            weights["Orianna"] = 3.0

        total = sum(weights.values())

        predictions = [
            {
                "champion": champion,
                "probability": weight / total
            }
            for champion, weight in weights.items()
        ]

        predictions.sort(
            key=lambda item: -item["probability"]
        )

        return predictions[:top_k]

    def predict_win(self, draft):
        """
        Symuluje pomocniczą predykcję zwycięstwa.
        """

        blue_probability = 0.5

        if "Ahri" in draft.get_team_picks("blue"):

            blue_probability += 0.02

        if "Ahri" in draft.get_team_picks("red"):

            blue_probability -= 0.02

        return {
            "blue": blue_probability,
            "red": 1.0 - blue_probability
        }


@pytest.fixture
def manager():

    return FakeModelManager()


@pytest.fixture
def engine(manager):

    return PickEngine(manager)


@pytest.fixture
def draft(manager):

    draft = DraftState(
        champions=manager.champions,
        blue_first_pick=True
    )

    # Pierwsze sześć banów.
    for champion in [
        "Garen",
        "Darius",
        "Rumble",
        "Teemo",
        "Lux",
        "Yasuo"
    ]:

        draft.apply_action(champion)

    return draft


@pytest.fixture
def plan(manager):

    return DraftPlan(
        role_engine=manager.role_engine,
        side="blue"
    )


@pytest.fixture
def partial_draft(draft):
    """
    Blue: Vi
    Red: Zed, Jinx

    Następny ruch należy do Blue.
    """

    draft.apply_action("Vi")
    draft.apply_action("Zed")
    draft.apply_action("Jinx")

    return draft


# ==================================================
# KONFIGURACJA
# ==================================================

def test_default_weights(engine):

    assert sum(
        engine.get_weights().values()
    ) == pytest.approx(1.0)


def test_invalid_weights(engine):

    with pytest.raises(ValueError):

        engine.set_weights({
            "champion": 0.9
        })


def test_unknown_weight(engine):

    with pytest.raises(ValueError):

        engine.set_weights({
            "unknown": 0.1
        })


def test_weights_copy(engine):

    weights = engine.get_weights()

    weights["champion"] = 0.9

    assert engine.get_weights()["champion"] == 0.15


# ==================================================
# KANDYDACI
# ==================================================

def test_candidates(engine, draft):

    candidates = engine.get_candidates(
        draft,
        "blue"
    )

    assert candidates


def test_unavailable_candidates(engine, draft):

    candidates = engine.get_candidates(
        draft,
        "blue"
    )

    unavailable = draft.get_unavailable_champions()

    for candidate in candidates:

        assert candidate["champion"] not in unavailable


def test_position_filter(engine, draft):

    candidates = engine.get_candidates(
        draft,
        "blue",
        position="mid"
    )

    assert candidates

    for candidate in candidates:

        assert candidate["positions"] == ["mid"]


def test_flex_candidate(engine, draft):

    candidates = engine.get_candidates(
        draft,
        "blue"
    )

    poppy = next(
        item
        for item in candidates
        if item["champion"] == "Poppy"
    )

    assert set(poppy["positions"]) == {
        "top",
        "jng",
        "sup"
    }


def test_occupied_role(engine, partial_draft):

    candidates = engine.get_candidates(
        partial_draft,
        "blue"
    )

    for candidate in candidates:

        assert "jng" not in candidate["positions"]


# ==================================================
# STATYSTYKI
# ==================================================

def test_champion_statistics(engine):

    ahri = engine.evaluate_champion("Ahri")

    orianna = engine.evaluate_champion("Orianna")

    assert ahri["score"] > orianna["score"]

    assert ahri["games"] == 100


def test_unknown_statistics(engine):

    result = engine.evaluate_champion(
        "Unknown"
    )

    assert result["score"] == 0.5

    assert result["games"] == 0


def test_synergy(engine):

    ahri = engine.evaluate_synergy(
        "Ahri",
        ["Vi"]
    )

    orianna = engine.evaluate_synergy(
        "Orianna",
        ["Vi"]
    )

    assert ahri["score"] > orianna["score"]


def test_empty_synergy(engine):

    result = engine.evaluate_synergy(
        "Ahri",
        []
    )

    assert result["score"] == 0.5

    assert result["details"] == []


def test_planned_synergy(engine):

    result = engine.evaluate_synergy(
        "Ahri",
        [],
        planned_allies=["Vi"]
    )

    assert result["details"][0]["source"] == "planned"

    assert result["details"][0]["weight"] == 0.5


def test_duplicate_synergy(engine):

    result = engine.evaluate_synergy(
        "Ahri",
        ["Vi"],
        planned_allies=["Vi"]
    )

    assert len(result["details"]) == 1

    assert result["details"][0]["source"] == "picked"


def test_counter_statistics(engine):

    ahri = engine.evaluate_counters(
        "Ahri",
        ["Zed"]
    )

    orianna = engine.evaluate_counters(
        "Orianna",
        ["Zed"]
    )

    assert ahri["score"] > orianna["score"]


def test_empty_counters(engine):

    result = engine.evaluate_counters(
        "Ahri",
        []
    )

    assert result["score"] == 0.5


# ==================================================
# PLANOWANA KOMPOZYCJA
# ==================================================

def test_preferred_champion(engine, draft, plan):

    plan.set_champion("mid", "Ahri")

    preferred = engine.evaluate_plan(
        draft,
        "blue",
        "Ahri",
        "mid",
        plan
    )

    alternative = engine.evaluate_plan(
        draft,
        "blue",
        "Orianna",
        "mid",
        plan
    )

    assert preferred["score"] > alternative["score"]


def test_locked_preference(engine, draft, plan):

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    result = engine.evaluate_plan(
        draft,
        "blue",
        "Ahri",
        "mid",
        plan
    )

    assert result["preferred"]

    assert result["locked"]

    assert result["score"] == 1.0


def test_locked_conflict(engine, draft, plan):

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    result = engine.evaluate_plan(
        draft,
        "blue",
        "Orianna",
        "mid",
        plan
    )

    assert result["score"] == 0.0


def test_compatible_planned_allies(
    engine,
    draft,
    plan
):

    plan.set_champion("jng", "Vi")

    plan.set_champion("mid", "Ahri")

    allies = engine.get_compatible_planned_allies(
        draft,
        "blue",
        "Gnar",
        "top",
        plan
    )

    assert set(allies) == {
        "Vi",
        "Ahri"
    }


def test_exclude_conflicting_planned_ally(
    engine,
    draft,
    plan
):

    plan.set_champion("mid", "Ahri")

    allies = engine.get_compatible_planned_allies(
        draft,
        "blue",
        "Orianna",
        "mid",
        plan
    )

    assert "Ahri" not in allies


# ==================================================
# MODELE ML
# ==================================================

def test_pick_probabilities(engine, draft):

    probabilities = engine.get_pick_probabilities(
        draft
    )

    assert sum(
        probabilities.values()
    ) == pytest.approx(1.0)


def test_pick_probability_score(engine, draft):

    probabilities = engine.get_pick_probabilities(
        draft
    )

    result = engine.evaluate_pick_probability(
        "Ahri",
        probabilities
    )

    assert result["score"] == pytest.approx(1.0)


def test_win_change(engine, draft):

    result = engine.evaluate_win_change(
        draft,
        "blue",
        "Ahri",
        0.5
    )

    assert result["difference_pp"] == pytest.approx(2.0)

    assert result["score"] > 0.5


def test_neutral_win_change(engine, draft):

    result = engine.evaluate_win_change(
        draft,
        "blue",
        "Gnar",
        0.5
    )

    assert result["score"] == pytest.approx(0.5)


# ==================================================
# RANKING
# ==================================================

def test_recommendations(engine, draft):

    results = engine.recommend(
        draft,
        "blue",
        top_k=5
    )

    assert len(results) == 5


def test_score_range(engine, draft):

    results = engine.recommend(
        draft,
        "blue",
        top_k=100
    )

    for item in results:

        assert 0 <= item["score"] <= 100


def test_sorted_recommendations(engine, draft):

    results = engine.recommend(
        draft,
        "blue"
    )

    scores = [
        item["score"]
        for item in results
    ]

    assert scores == sorted(
        scores,
        reverse=True
    )


def test_unique_recommendations(engine, draft):

    results = engine.recommend(
        draft,
        "blue",
        top_k=100
    )

    champions = [
        item["champion"]
        for item in results
    ]

    assert len(champions) == len(set(champions))


def test_recommend_for_position(engine, draft):

    results = engine.recommend_for_position(
        draft,
        "blue",
        "mid"
    )

    assert results

    for item in results:

        assert item["position"] == "mid"


def test_strategic_preference(
    engine,
    partial_draft,
    plan
):

    plan.set_champion("mid", "Ahri")

    results = engine.recommend_for_position(
        partial_draft,
        "blue",
        "mid",
        plan=plan
    )

    assert results[0]["champion"] == "Ahri"


def test_recommendation_components(engine, draft):

    result = engine.recommend(
        draft,
        "blue",
        top_k=1
    )[0]

    assert set(result["components"]) == {
        "champion",
        "synergy",
        "counter",
        "plan",
        "pick_prediction",
        "win_prediction"
    }


def test_position_scores(engine, draft):

    results = engine.recommend(
        draft,
        "blue",
        top_k=100
    )

    poppy = next(
        item
        for item in results
        if item["champion"] == "Poppy"
    )

    assert set(poppy["position_scores"]) == {
        "top",
        "jng",
        "sup"
    }

    assert poppy["score"] == max(
        poppy["position_scores"].values()
    )


# ==================================================
# WALIDACJA I BEZPIECZEŃSTWO STANU
# ==================================================

def test_invalid_side(engine, draft):

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            "green"
        )


def test_wrong_turn(engine, draft):

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            "red"
        )


def test_ban_phase(engine, manager):

    draft = DraftState(
        champions=manager.champions
    )

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            "blue"
        )


def test_invalid_top_k(engine, draft):

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            "blue",
            top_k=0
        )


def test_wrong_plan_side(engine, draft, manager):

    plan = DraftPlan(
        manager.role_engine,
        side="red"
    )

    with pytest.raises(ValueError):

        engine.recommend(
            draft,
            "blue",
            plan=plan
        )


def test_draft_not_modified(engine, draft):

    original_state = draft.state.copy()

    original_history = draft.history.copy()

    original_step = draft.current_step

    engine.recommend(
        draft,
        "blue"
    )

    assert draft.state == original_state

    assert draft.history == original_history

    assert draft.current_step == original_step


def test_plan_not_modified(engine, draft, plan):

    plan.set_champion("mid", "Ahri")

    original_plan = plan.to_dict()

    engine.recommend(
        draft,
        "blue",
        plan=plan
    )

    assert plan.to_dict() == original_plan