import pytest

from src.draft_state import DraftState
from src.role_engine import RoleEngine
from src.draft_plan import DraftPlan


@pytest.fixture
def engine():
    """Przygotowuje kontrolowane dane o pozycjach."""

    return RoleEngine({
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


@pytest.fixture
def plan(engine):
    """Tworzy pusty plan drużyny Blue."""

    return DraftPlan(
        role_engine=engine,
        side="blue"
    )


@pytest.fixture
def draft(engine):
    """Tworzy pusty stan draftu."""

    return DraftState(
        champions=list(engine.champion_roles),
        blue_first_pick=True
    )


@pytest.fixture
def complete_plan(plan):
    """Przygotowuje pełną planowaną kompozycję."""

    plan.set_champion("top", "Gnar")
    plan.set_champion("jng", "Vi", locked=True)
    plan.set_champion("mid", "Ahri", locked=True)
    plan.set_champion("bot", "Jinx")
    plan.set_champion("sup", "Nautilus")

    return plan


def apply_first_bans(draft):
    """Wykonuje pierwsze sześć banów."""

    for champion in [
        "Garen",
        "Darius",
        "Rumble",
        "Teemo",
        "Zed",
        "Yasuo"
    ]:

        draft.apply_action(champion)


# ==================================================
# PODSTAWOWE OPERACJE
# ==================================================

def test_empty_plan(plan):

    assert plan.is_empty()
    assert not plan.is_complete()
    assert plan.is_valid()


def test_set_champion(plan):

    plan.set_champion("mid", "Ahri")

    assert plan.get_champion("mid") == "Ahri"


def test_replace_champion(plan):

    plan.set_champion("mid", "Ahri")
    plan.set_champion("mid", "Orianna")

    assert plan.get_champion("mid") == "Orianna"


def test_remove_champion(plan):

    plan.set_champion("mid", "Ahri")
    plan.remove_champion("mid")

    assert plan.get_champion("mid") is None


def test_invalid_position(plan):

    with pytest.raises(ValueError):

        plan.set_champion("invalid", "Ahri")


def test_invalid_champion_role(plan):

    with pytest.raises(ValueError):

        plan.set_champion("top", "Ahri")


def test_unknown_champion(plan):

    with pytest.raises(ValueError):

        plan.set_champion("mid", "Unknown")


def test_duplicate_champion(plan):

    plan.set_champion("top", "Poppy")

    with pytest.raises(ValueError):

        plan.set_champion("jng", "Poppy")


def test_flex_champion(plan):

    plan.set_champion("jng", "Poppy")

    assert plan.get_champion("jng") == "Poppy"

    assert plan.is_valid()


def test_complete_plan(complete_plan):

    assert complete_plan.is_complete()
    assert complete_plan.is_valid()

    assert len(
        complete_plan.get_planned_champions()
    ) == 5


def test_empty_positions(plan):

    plan.set_champion("mid", "Ahri")

    assert set(plan.get_empty_positions()) == {
        "top",
        "jng",
        "bot",
        "sup"
    }


def test_clear_plan(complete_plan):

    complete_plan.clear()

    assert complete_plan.is_empty()

    assert complete_plan.get_locked_positions() == []


# ==================================================
# BLOKOWANIE PREFERENCJI
# ==================================================

def test_lock_position(plan):

    plan.set_champion("mid", "Ahri")

    plan.lock_position("mid")

    assert plan.is_locked("mid")


def test_unlock_position(plan):

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    plan.unlock_position("mid")

    assert not plan.is_locked("mid")


def test_lock_empty_position(plan):

    with pytest.raises(ValueError):

        plan.lock_position("mid")


def test_remove_locked_champion(plan):

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    plan.remove_champion("mid")

    assert not plan.is_locked("mid")


def test_locked_champions(complete_plan):

    assert set(
        complete_plan.get_locked_champions()
    ) == {
        "Vi",
        "Ahri"
    }


def test_locked_roles(complete_plan):

    assert complete_plan.get_locked_roles() == {
        "Vi": "jng",
        "Ahri": "mid"
    }


def test_manual_replace_locked_champion(plan):

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    plan.set_champion("mid", "Orianna")

    assert plan.get_champion("mid") == "Orianna"

    assert plan.is_locked("mid")


def test_picked_locked_roles(plan, draft):

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    plan.set_champion(
        "jng",
        "Vi",
        locked=True
    )

    apply_first_bans(draft)

    draft.apply_action("Ahri")

    assert plan.get_picked_locked_roles(draft) == {
        "Ahri": "mid"
    }


# ==================================================
# STATUSY BOHATERÓW
# ==================================================

def test_empty_status(plan, draft):

    assert plan.get_champion_status(
        draft,
        "mid"
    ) == "empty"


def test_available_status(plan, draft):

    plan.set_champion("mid", "Ahri")

    assert plan.get_champion_status(
        draft,
        "mid"
    ) == "available"


def test_banned_status(plan, draft):

    plan.set_champion("mid", "Ahri")

    draft.apply_action("Ahri")

    assert plan.get_champion_status(
        draft,
        "mid"
    ) == "banned"


def test_picked_status(plan, draft):

    plan.set_champion("mid", "Ahri")

    apply_first_bans(draft)

    draft.apply_action("Ahri")

    assert plan.get_champion_status(
        draft,
        "mid"
    ) == "picked"


def test_enemy_picked_status(plan, draft):

    plan.set_champion("mid", "Ahri")

    apply_first_bans(draft)

    # Pierwszy pick Blue.
    draft.apply_action("Vi")

    # Pierwszy pick Red.
    draft.apply_action("Ahri")

    assert plan.get_champion_status(
        draft,
        "mid"
    ) == "enemy_picked"


def test_red_side_status(engine, draft):

    plan = DraftPlan(
        role_engine=engine,
        side="red"
    )

    plan.set_champion("mid", "Ahri")

    apply_first_bans(draft)

    draft.apply_action("Vi")
    draft.apply_action("Ahri")

    assert plan.get_champion_status(
        draft,
        "mid"
    ) == "picked"


def test_available_planned_champions(
    complete_plan,
    draft
):

    draft.apply_action("Ahri")

    available = (
        complete_plan
        .get_available_planned_champions(draft)
    )

    assert "Ahri" not in available

    assert len(available) == 4


def test_unavailable_planned_champions(
    complete_plan,
    draft
):

    draft.apply_action("Ahri")

    assert (
        complete_plan
        .get_unavailable_planned_champions(draft)
    ) == ["Ahri"]


# ==================================================
# ZGODNOŚĆ Z DRAFTEM
# ==================================================

def test_compatible_empty_draft(
    complete_plan,
    draft
):

    assert complete_plan.is_compatible_with_draft(
        draft
    )


def test_incompatible_banned_champion(
    complete_plan,
    draft
):

    draft.apply_action("Ahri")

    assert not (
        complete_plan.is_compatible_with_draft(draft)
    )


def test_compatible_picked_champion(
    complete_plan,
    draft
):

    apply_first_bans(draft)

    draft.apply_action("Ahri")

    assert complete_plan.is_compatible_with_draft(
        draft
    )


def test_incompatible_extra_champion(
    complete_plan,
    draft
):

    apply_first_bans(draft)

    # Pełny plan zawiera Ahri na MID.
    # Wybranie Orianny uniemożliwia realizację
    # całego pierwotnego planu.
    draft.apply_action("Orianna")

    assert not (
        complete_plan.is_compatible_with_draft(draft)
    )


def test_flex_compatibility(plan, draft):

    plan.set_champion("top", "Gnar")

    apply_first_bans(draft)

    draft.apply_action("Poppy")

    # Poppy może zagrać na JNG lub SUP,
    # pozostawiając TOP dla Gnara.
    assert plan.is_compatible_with_draft(draft)


def test_partial_plan_conflict(plan, draft):

    plan.set_champion("mid", "Ahri")

    apply_first_bans(draft)

    draft.apply_action("Orianna")

    assert not plan.is_compatible_with_draft(
        draft
    )


# ==================================================
# KOPIOWANIE I SERIALIZACJA
# ==================================================

def test_clone(complete_plan):

    cloned = complete_plan.clone()

    assert cloned.to_dict() == (
        complete_plan.to_dict()
    )

    cloned.set_champion("mid", "Orianna")

    assert complete_plan.get_champion("mid") == "Ahri"

    assert cloned.get_champion("mid") == "Orianna"


def test_serialization(complete_plan, engine):

    data = complete_plan.to_dict()

    restored = DraftPlan.from_dict(
        engine,
        data
    )

    assert restored.to_dict() == data


def test_plan_copy(plan):

    plan.set_champion("mid", "Ahri")

    copied = plan.get_plan()

    copied["mid"] = "Orianna"

    assert plan.get_champion("mid") == "Ahri"


def test_analysis(complete_plan, draft):

    result = complete_plan.analyze(draft)

    assert result["is_complete"]
    assert result["is_valid"]
    assert result["is_compatible"]

    assert result["positions"]["mid"] == {
        "champion": "Ahri",
        "locked": True,
        "status": "available"
    }


def test_analysis_does_not_modify_draft(
    complete_plan,
    draft
):

    original_state = draft.state.copy()
    original_history = draft.history.copy()
    original_step = draft.current_step

    complete_plan.analyze(draft)

    assert draft.state == original_state
    assert draft.history == original_history
    assert draft.current_step == original_step


def test_invalid_side(engine):

    with pytest.raises(ValueError):

        DraftPlan(
            role_engine=engine,
            side="invalid"
        )