import pytest

from src.model_manager import ModelManager
from src.role_engine import RoleEngine


@pytest.fixture(scope="module")
def manager():
    """Wczytuje modele raz dla całego modułu."""

    return ModelManager()


@pytest.fixture
def draft(manager):
    """Tworzy nowy draft przed każdym testem."""

    return manager.create_draft()


@pytest.fixture
def partial_draft(manager):
    """
    Przygotowuje kontrolowany draft.

    Blue: Ahri, Vi
    Red: Jinx, Nautilus
    """

    draft = manager.create_draft()

    picks = [
        "Ahri",
        "Jinx",
        "Nautilus",
        "Vi"
    ]

    # Wybieramy sześć dowolnych banów, które
    # nie kolidują z bohaterami potrzebnymi do testów.
    protected = set(picks) | {
        "Poppy",
        "Orianna",
        "Gnar"
    }

    bans = [
        champion
        for champion in draft.get_available_champions()
        if champion not in protected
    ][:6]

    for champion in bans + picks:
        draft.apply_action(champion)

    return draft


def test_role_engine_loading(manager):
    """Sprawdza inicjalizację RoleEngine."""

    assert isinstance(
        manager.role_engine,
        RoleEngine
    )


def test_empty_draft_role_analysis(manager, draft):
    """W pustym drafcie wszystkie pozycje są wolne."""

    analysis = manager.analyze_team_roles(
        draft,
        "blue"
    )

    assert analysis["valid"]

    assert analysis["assignment_count"] == 1

    for role in analysis["roles"].values():
        assert role["status"] == "open"


def test_opponent_role_analysis(manager, partial_draft):
    """Sprawdza analizę pozycji przeciwnika."""

    analysis = manager.analyze_opponent_roles(
        partial_draft,
        own_side="blue"
    )

    assert analysis["valid"]

    assert analysis["roles"]["bot"]["status"] == "occupied"

    assert analysis["roles"]["sup"]["status"] == "occupied"


def test_role_aware_empty_draft(manager, draft):
    """Przed draftem analizujemy wszystkie pozycje."""

    result = manager.predict_role_aware_opponent_intent(
        draft=draft,
        own_side="blue"
    )

    assert result["valid"]
    assert result["status"] == "active"

    assert set(result["predictions"]) == {
        "top",
        "jng",
        "mid",
        "bot",
        "sup"
    }


def test_role_aware_partial_draft(
    manager,
    partial_draft
):
    """Nie analizujemy jednoznacznie zajętych pozycji."""

    result = manager.predict_role_aware_opponent_intent(
        draft=partial_draft,
        own_side="blue"
    )

    assert result["valid"]

    assert set(result["predictions"]) == {
        "top",
        "jng",
        "mid"
    }


def test_role_aware_champion_compatibility(
    manager,
    partial_draft
):
    """
    Każdy przewidywany bohater musi pasować
    do aktualnej kompozycji przeciwnika.
    """

    result = manager.predict_role_aware_opponent_intent(
        draft=partial_draft,
        own_side="blue",
        top_k=200
    )

    opponent_picks = partial_draft.get_team_picks(
        "red"
    )

    for position, predictions in (
        result["predictions"].items()
    ):

        for item in predictions:

            candidate_roles = (
                manager.role_engine.get_candidate_roles(
                    opponent_picks,
                    item["champion"]
                )
            )

            assert position in candidate_roles


def test_role_aware_unavailable_champions(
    manager,
    partial_draft
):
    """Nie przewidujemy niedostępnych bohaterów."""

    result = manager.predict_role_aware_opponent_intent(
        draft=partial_draft,
        own_side="blue",
        top_k=200
    )

    unavailable = (
        partial_draft.get_unavailable_champions()
    )

    for predictions in result["predictions"].values():

        for item in predictions:

            assert item["champion"] not in unavailable


def test_compatible_pick_candidates(
    manager,
    partial_draft
):
    """Sprawdza zgodność kandydatów do pickowania."""

    candidates = manager.get_compatible_picks(
        partial_draft,
        "blue"
    )

    picks = partial_draft.get_team_picks("blue")

    assert candidates

    for champion in candidates:

        assert manager.role_engine.can_add_champion(
            picks,
            champion
        )


def test_compatible_ban_candidates(
    manager,
    partial_draft
):
    """Sprawdza zgodność kandydatów do banowania."""

    candidates = manager.get_compatible_bans(
        partial_draft,
        "blue"
    )

    opponent_picks = partial_draft.get_team_picks(
        "red"
    )

    assert candidates

    for champion in candidates:

        assert manager.role_engine.can_add_champion(
            opponent_picks,
            champion
        )


def test_protected_ban_candidates(
    manager,
    partial_draft
):
    """Chroni bohaterów z naszej planowanej kompozycji."""

    protected = {
        "Poppy",
        "Orianna",
        "Gnar"
    }

    candidates = manager.get_compatible_bans(
        draft=partial_draft,
        side="blue",
        planned_champions=protected
    )

    assert not protected.intersection(candidates)


def test_role_aware_red_side(manager, draft):
    """Sprawdza analizę z perspektywy drużyny Red."""

    result = manager.predict_role_aware_opponent_intent(
        draft=draft,
        own_side="red"
    )

    assert result["side"] == "blue"

    for predictions in result["predictions"].values():

        for item in predictions:

            assert item["side"] == "blue"


def test_role_aware_locked_roles(manager, draft):
    """Sprawdza wymuszenie pozycji flex picka."""

    bans = [
        champion
        for champion in draft.get_available_champions()
        if champion != "Poppy"
    ][:6]

    for champion in bans:
        draft.apply_action(champion)

    # Pierwszy pick Blue.
    draft.apply_action("Poppy")

    result = manager.predict_role_aware_team_intent(
        draft=draft,
        side="blue",
        locked_roles={"Poppy": "jng"}
    )

    assert result["valid"]

    assert "jng" not in result["predictions"]

    assert (
        result["role_analysis"]["roles"]["jng"]["status"]
        == "occupied"
    )


def test_invalid_composition(manager, draft):
    """
    Niepoprawna kompozycja powinna zwrócić
    jednoznaczną informację o błędzie analizy.
    """

    mid_only = [
        champion
        for champion in manager.champions
        if manager.role_engine.get_champion_roles(
            champion
        ) == ["mid"]
    ]

    assert len(mid_only) >= 2

    selected = mid_only[:2]

    bans = [
        champion
        for champion in draft.get_available_champions()
        if champion not in selected
    ][:6]

    for champion in bans:
        draft.apply_action(champion)

    # Pierwszy pick Blue.
    draft.apply_action(selected[0])

    # Dwa picki Red.
    for _ in range(2):

        champion = next(
            champion
            for champion in draft.get_available_champions()
            if champion not in selected
        )

        draft.apply_action(champion)

    # Drugi pick Blue - konflikt pozycji.
    draft.apply_action(selected[1])

    result = manager.predict_role_aware_team_intent(
        draft=draft,
        side="blue"
    )

    assert not result["valid"]

    assert result["status"] == "invalid_composition"

    assert result["predictions"] == {}


def test_role_aware_does_not_modify_draft(
    manager,
    partial_draft
):
    """Analiza nie może zmieniać aktualnego draftu."""

    original_state = partial_draft.state.copy()
    original_history = partial_draft.history.copy()
    original_step = partial_draft.current_step

    manager.predict_role_aware_opponent_intent(
        draft=partial_draft,
        own_side="blue"
    )

    assert partial_draft.state == original_state
    assert partial_draft.history == original_history
    assert partial_draft.current_step == original_step