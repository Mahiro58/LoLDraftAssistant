import pytest
import numpy as np

from src.model_manager import ModelManager
from src.draft_assistant import DraftAssistant


@pytest.fixture(scope="module")
def manager():
    """
    Ładujemy rzeczywiste modele tylko raz,
    dla wszystkich testów w tym pliku.
    """

    return ModelManager()


@pytest.fixture
def assistant(manager):

    return DraftAssistant(manager=manager)


@pytest.fixture
def planned_assistant(assistant):

    assistant.set_planned_champion("top", "Gnar")

    assistant.set_planned_champion("jng", "Wukong")

    assistant.set_planned_champion("mid", "Orianna")

    assistant.set_planned_champion("bot", "Jinx")

    assistant.set_planned_champion("sup", "Lulu")

    return assistant


# ==================================================
# INICJALIZACJA
# ==================================================

def test_initialization(assistant):

    assert assistant.manager is not None

    assert assistant.pick_engine is not None

    assert assistant.ban_engine is not None

    assert assistant.composition_evaluator is not None

    assert assistant.get_own_side() == "blue"

    assert assistant.get_opponent_side() == "red"


def test_invalid_side(manager):

    with pytest.raises(ValueError):

        DraftAssistant(
            manager=manager,
            own_side="green"
        )


def test_champion_count(assistant):

    assert len(assistant.get_champions()) == 173


def test_initial_state(assistant):

    state = assistant.get_state()

    assert state["current_step"] == 0

    assert state["finished"] is False

    assert state["own_turn"] is True

    assert len(state["available_champions"]) == 173


def test_red_side(manager):

    assistant = DraftAssistant(
        manager=manager,
        own_side="red",
        blue_first_pick=True
    )

    assert assistant.get_own_side() == "red"

    assert assistant.get_opponent_side() == "blue"

    assert not assistant.is_own_turn()


def test_red_first_pick(manager):

    assistant = DraftAssistant(
        manager=manager,
        own_side="red",
        blue_first_pick=False
    )

    assert assistant.is_own_turn()

    assert assistant.get_next_action()["side"] == "red"


# ==================================================
# PRZEBIEG DRAFTU
# ==================================================

def test_apply_action(assistant):

    result = assistant.apply_action("Orianna")

    assert result["action"] == "ban"

    assert assistant.get_state()["current_step"] == 1

    assert "Orianna" in assistant.get_unavailable_champions()


def test_duplicate_champion(assistant):

    assistant.apply_action("Orianna")

    with pytest.raises(ValueError):

        assistant.apply_action("Orianna")


def test_unknown_champion(assistant):

    with pytest.raises(ValueError):

        assistant.apply_action("Unknown")


def test_undo_action(assistant):

    assistant.apply_action("Orianna")

    assistant.undo_action()

    assert assistant.get_state()["current_step"] == 0

    assert "Orianna" in assistant.get_available_champions()


def test_reset(assistant):

    assistant.apply_action("Orianna")

    assistant.reset()

    assert assistant.get_state()["current_step"] == 0

    assert len(assistant.get_available_champions()) == 173


def test_reset_change_side(assistant):

    assistant.reset(
        own_side="red",
        blue_first_pick=False
    )

    assert assistant.get_own_side() == "red"

    assert assistant.is_own_turn()


def test_full_draft(assistant):

    while not assistant.is_finished():

        champion = assistant.get_available_champions()[0]

        assistant.apply_action(champion)

    state = assistant.get_state()

    assert state["current_step"] == 20

    assert len(state["blue"]["picks"]) == 5

    assert len(state["red"]["picks"]) == 5

    assert len(state["blue"]["bans"]) == 5

    assert len(state["red"]["bans"]) == 5

    assert assistant.get_next_action() is None

    assert assistant.recommend_next_action() == []


# ==================================================
# PLANOWANIE KOMPOZYCJI
# ==================================================

def test_set_plan(assistant):

    assistant.set_planned_champion(
        "mid",
        "Orianna"
    )

    assert assistant.get_plan()["mid"] == "Orianna"


def test_remove_plan(assistant):

    assistant.set_planned_champion(
        "mid",
        "Orianna"
    )

    assistant.remove_planned_champion(
        "mid"
    )

    assert assistant.get_plan()["mid"] is None


def test_lock_plan(assistant):

    assistant.set_planned_champion(
        "mid",
        "Orianna",
        locked=True
    )

    assert assistant.plan.is_locked(
        "mid"
    )


def test_unlock_plan(assistant):

    assistant.set_planned_champion(
        "mid",
        "Orianna",
        locked=True
    )

    assistant.unlock_planned_position("mid")

    assert not assistant.plan.is_locked("mid")


def test_clear_plan(planned_assistant):

    planned_assistant.clear_plan()

    assert all(
        champion is None

        for champion
        in planned_assistant.get_plan().values()
    )


def test_compatible_plan(planned_assistant):

    assert planned_assistant.is_plan_compatible()


def test_banned_plan(planned_assistant):

    planned_assistant.apply_action("Orianna")

    assert not planned_assistant.is_plan_compatible()


def test_reset_keep_plan(planned_assistant):

    before = planned_assistant.get_plan()

    planned_assistant.reset(
        keep_plan=True
    )

    assert planned_assistant.get_plan() == before


def test_reset_clear_plan(planned_assistant):

    planned_assistant.reset(
        keep_plan=False
    )

    assert planned_assistant.plan.is_empty()


def test_reset_change_side_clears_plan(
    planned_assistant
):

    planned_assistant.reset(
        own_side="red",
        keep_plan=True
    )

    assert planned_assistant.plan.is_empty()

    assert planned_assistant.plan.side == "red"


# ==================================================
# RĘCZNE PRZYPISANIA POZYCJI
# ==================================================

def prepare_enemy_picks(assistant):
    """Przygotowuje znaną częściową kompozycję."""

    for champion in [
        # Bany
        "Rumble",
        "Ryze",
        "Nocturne",
        "Vi",
        "Akali",
        "Jayce",

        # Blue TOP
        "Gnar",

        # Red ADC i support
        "Jinx",
        "Nautilus"
    ]:

        assistant.apply_action(champion)


def test_lock_opponent_role(assistant):

    prepare_enemy_picks(assistant)

    assistant.lock_opponent_role(
        "Jinx",
        "bot"
    )

    assert (
        assistant.get_opponent_locked_roles()["Jinx"]
        == "bot"
    )


def test_invalid_opponent_role(assistant):

    prepare_enemy_picks(assistant)

    with pytest.raises(ValueError):

        assistant.lock_opponent_role(
            "Jinx",
            "jng"
        )


def test_lock_unpicked_opponent(assistant):

    with pytest.raises(ValueError):

        assistant.lock_opponent_role(
            "Jinx",
            "bot"
        )


def test_unlock_opponent_role(assistant):

    prepare_enemy_picks(assistant)

    assistant.lock_opponent_role(
        "Jinx",
        "bot"
    )

    assistant.unlock_opponent_role("Jinx")

    assert assistant.get_opponent_locked_roles() == {}


def test_undo_removes_opponent_lock(assistant):

    prepare_enemy_picks(assistant)

    assistant.lock_opponent_role(
        "Nautilus",
        "sup"
    )

    assistant.undo_action()

    assert (
        "Nautilus"
        not in assistant.get_opponent_locked_roles()
    )


# ==================================================
# PREDYKCJE
# ==================================================

def test_predict_win(assistant):

    result = assistant.predict_win()

    assert np.isclose(
        result["blue"] + result["red"],
        1.0
    )

    assert result["own"] == result["blue"]


def test_predict_opponent(assistant):

    result = assistant.predict_opponent(
        top_k=5
    )

    assert result["valid"]

    assert len(result["predictions"]) == 5


def test_opponent_next_pick_before_pick_phase(
    assistant
):

    assert assistant.predict_opponent_next_pick() == []


def test_opponent_next_pick(assistant):

    for champion in [
        "Rumble",
        "Ryze",
        "Nocturne",
        "Vi",
        "Akali",
        "Jayce",
        "Gnar"
    ]:

        assistant.apply_action(champion)

    result = assistant.predict_opponent_next_pick(
        top_k=5
    )

    assert len(result) == 5


# ==================================================
# REKOMENDACJE BANÓW I PICKÓW
# ==================================================

def test_recommend_bans(planned_assistant):

    recommendations = (
        planned_assistant.recommend_bans(
            top_k=5
        )
    )

    assert len(recommendations) == 5

    protected = set(
        planned_assistant.plan.get_planned_champions()
    )

    assert all(
        item["champion"] not in protected

        for item in recommendations
    )


def test_no_ban_recommendations_on_enemy_turn(
    assistant
):

    assistant.apply_action("Orianna")

    assert assistant.recommend_bans() == []


def test_no_picks_during_ban_phase(assistant):

    assert assistant.recommend_picks() == []


def test_recommend_picks(assistant):

    for champion in [
        "Rumble",
        "Ryze",
        "Nocturne",
        "Vi",
        "Akali",
        "Jayce"
    ]:

        assistant.apply_action(champion)

    recommendations = assistant.recommend_picks(
        top_k=5
    )

    assert len(recommendations) == 5


def test_automatic_recommendations(assistant):

    recommendations = assistant.recommend_next_action(
        top_k=5
    )

    assert len(recommendations) == 5


def test_protected_ban(planned_assistant):

    result = planned_assistant.evaluate_ban(
        "Orianna"
    )

    assert result["legal"]

    assert not result["recommended"]


# ==================================================
# OCENA KOMPOZYCJI
# ==================================================

def test_current_composition(assistant):

    result = assistant.evaluate_current_composition()

    assert not result["hypothetical"]

    assert 0 <= result["blue_win_probability"] <= 1


def test_planned_composition(planned_assistant):

    result = (
        planned_assistant.evaluate_planned_composition(
            scenario_count=3
        )
    )

    assert result["complete"]

    assert 1 <= len(result["scenarios"]) <= 3


def test_compare_planned_pick(planned_assistant):

    before = planned_assistant.get_plan().copy()

    result = planned_assistant.compare_planned_pick(
        position="jng",
        alternative_champion="Lee Sin",
        scenario_count=3
    )

    assert result["original_champion"] == "Wukong"

    assert result["alternative_champion"] == "Lee Sin"

    assert result["scenario_count"] > 0

    assert planned_assistant.get_plan() == before

    assert -100 <= result["win_difference_pp"] <= 100


def test_compare_empty_position(assistant):

    with pytest.raises(ValueError):

        assistant.compare_planned_pick(
            position="jng",
            alternative_champion="Lee Sin"
        )


# ==================================================
# BEZPIECZEŃSTWO STANU
# ==================================================

def test_state_does_not_modify_original(assistant):

    state = assistant.get_state()

    state["blue"]["picks"].append("Jinx")

    assert assistant.draft.get_team_picks("blue") == []


def test_history_copy(assistant):

    assistant.apply_action("Orianna")

    state = assistant.get_state()

    state["history"][0]["champion"] = "Jinx"

    assert assistant.draft.history[0]["champion"] == (
        "Orianna"
    )