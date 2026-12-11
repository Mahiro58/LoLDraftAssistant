import pytest

from src.role_engine import RoleEngine
from src.draft_state import DraftState


@pytest.fixture
def engine():
    """
    Kontrolowane dane testowe.

    Nie korzystamy tutaj z rzeczywistych statystyk,
    ponieważ chcemy testować sam algorytm przypisywania
    pozycji, niezależnie od danych treningowych.
    """

    return RoleEngine({
        "Ahri": ["mid"],
        "Orianna": ["mid"],
        "Syndra": ["mid"],
        "Jinx": ["bot"],
        "Caitlyn": ["bot"],
        "Nautilus": ["sup"],
        "Leona": ["sup"],
        "Poppy": ["top", "jng", "sup"],
        "Vi": ["jng"],
        "Wukong": ["top", "jng"],
        "Gnar": ["top"],
        "Rumble": ["top"],
        "Garen": ["top"],
        "Darius": ["top"],
        "Lux": ["mid", "sup"],
        "Teemo": ["top"],
        "Zed": ["mid"],
        "Yasuo": ["mid", "bot"]
    })


@pytest.fixture
def draft(engine):
    """Tworzy pusty draft z testową listą bohaterów."""

    return DraftState(
        champions=list(engine.champion_roles),
        blue_first_pick=True
    )


@pytest.fixture
def partial_draft(draft):
    """
    Przygotowuje draft po pierwszych sześciu banach
    oraz czterech pickach.

    Blue: Ahri, Vi
    Red: Jinx, Nautilus
    """

    for champion in [
        "Garen",
        "Darius",
        "Lux",
        "Teemo",
        "Zed",
        "Yasuo",
        "Ahri",
        "Jinx",
        "Nautilus",
        "Vi"
    ]:

        draft.apply_action(champion)

    return draft


def test_champion_roles(engine):
    """Sprawdza odczytywanie pozycji bohaterów."""

    assert engine.get_champion_roles("Ahri") == ["mid"]

    assert set(engine.get_champion_roles("Poppy")) == {
        "top",
        "jng",
        "sup"
    }


def test_unknown_champion(engine):
    """Nieznany bohater nie posiada przypisanych pozycji."""

    assert engine.get_champion_roles("Unknown") == []


def test_flex_pick(engine):
    """Sprawdza rozpoznawanie flex picków."""

    assert engine.is_flex_pick("Poppy")
    assert engine.is_flex_pick("Wukong")
    assert not engine.is_flex_pick("Ahri")


def test_champions_for_role(engine):
    """Sprawdza wyszukiwanie bohaterów według pozycji."""

    champions = engine.get_champions_for_role("mid")

    assert "Ahri" in champions
    assert "Orianna" in champions
    assert "Jinx" not in champions


def test_empty_composition(engine):
    """Pusta kompozycja posiada jedno puste ustawienie."""

    assert engine.get_possible_assignments([]) == [{}]

    assert engine.is_composition_valid([])


def test_single_role_assignment(engine):
    """Sprawdza bohatera posiadającego jedną pozycję."""

    assignments = engine.get_possible_assignments(
        ["Ahri"]
    )

    assert assignments == [
        {"mid": "Ahri"}
    ]


def test_flex_assignments(engine):
    """Poppy powinna posiadać trzy możliwe ustawienia."""

    assignments = engine.get_possible_assignments(
        ["Poppy"]
    )

    assert len(assignments) == 3


def test_conflicting_roles(engine):
    """Dwóch bohaterów wyłącznie na MID tworzy konflikt."""

    assert not engine.is_composition_valid(
        ["Ahri", "Orianna"]
    )


def test_flex_with_occupied_role(engine):
    """Nautilus zajmuje SUP, ograniczając pozycje Poppy."""

    assignments = engine.get_possible_assignments(
        ["Poppy", "Nautilus"]
    )

    assert len(assignments) == 2

    for assignment in assignments:

        assert assignment["sup"] == "Nautilus"


def test_duplicate_champion(engine):
    """Kompozycja nie może zawierać duplikatów."""

    assert not engine.is_composition_valid(
        ["Ahri", "Ahri"]
    )


def test_locked_role(engine):
    """Sprawdza wymuszenie konkretnej pozycji."""

    assignments = engine.get_possible_assignments(
        ["Poppy", "Ahri"],
        locked_roles={"Poppy": "jng"}
    )

    assert assignments == [{
        "mid": "Ahri",
        "jng": "Poppy"
    }]


def test_invalid_locked_role(engine):
    """Ahri nie może zostać przypisana do TOP."""

    assert not engine.is_composition_valid(
        ["Ahri"],
        locked_roles={"Ahri": "top"}
    )


def test_locked_role_conflict(engine):
    """Dwóch bohaterów nie może zajmować jednej pozycji."""

    assert not engine.is_composition_valid(
        ["Poppy", "Vi"],
        locked_roles={"Poppy": "jng"}
    )


def test_complete_composition(engine):
    """Sprawdza poprawną pięcioosobową kompozycję."""

    champions = [
        "Gnar",
        "Vi",
        "Ahri",
        "Jinx",
        "Nautilus"
    ]

    assert engine.is_composition_complete(champions)


def test_incomplete_composition(engine):
    """Poprawna kompozycja może być niekompletna."""

    champions = ["Ahri", "Jinx"]

    assert engine.is_composition_valid(champions)

    assert not engine.is_composition_complete(
        champions
    )


def test_role_analysis(engine):
    """Sprawdza rozpoznawanie statusów pozycji."""

    analysis = engine.analyze_roles([
        "Poppy",
        "Jinx",
        "Nautilus"
    ])

    roles = analysis["roles"]

    assert analysis["valid"]
    assert analysis["assignment_count"] == 2

    assert roles["bot"]["status"] == "occupied"
    assert roles["sup"]["status"] == "occupied"
    assert roles["mid"]["status"] == "open"

    assert roles["top"]["status"] == "flexible"
    assert roles["jng"]["status"] == "flexible"


def test_invalid_role_analysis(engine):
    """Niepoprawna kompozycja zwraca status unknown."""

    analysis = engine.analyze_roles([
        "Ahri",
        "Orianna"
    ])

    assert not analysis["valid"]

    assert analysis["assignment_count"] == 0

    for role in analysis["roles"].values():

        assert role["status"] == "unknown"


def test_occupied_roles(engine):
    """Sprawdza pozycje jednoznacznie zajęte."""

    occupied = engine.get_occupied_roles([
        "Poppy",
        "Jinx",
        "Nautilus"
    ])

    assert set(occupied) == {
        "bot",
        "sup"
    }


def test_available_roles(engine):
    """Uwzględnia wolne oraz niejednoznaczne pozycje."""

    available = engine.get_available_roles([
        "Poppy",
        "Jinx",
        "Nautilus"
    ])

    assert set(available) == {
        "top",
        "jng",
        "mid"
    }


def test_can_add_champion(engine):
    """Sprawdza możliwość dodania nowego bohatera."""

    assert engine.can_add_champion(
        ["Ahri"],
        "Vi"
    )

    assert not engine.can_add_champion(
        ["Ahri"],
        "Orianna"
    )


def test_candidate_roles(engine):
    """Sprawdza pozycje dostępne dla nowego flex picka."""

    roles = engine.get_candidate_roles(
        ["Nautilus"],
        "Poppy"
    )

    assert set(roles) == {
        "top",
        "jng"
    }


def test_flex_reassignment(engine):
    """
    Poppy może zostać przesunięta na JNG lub SUP,
    dzięki czemu Gnar może zająć TOP.
    """

    assert engine.can_add_champion(
        ["Poppy"],
        "Gnar"
    )


def test_filter_compatible_champions(engine):
    """Sprawdza filtrowanie potencjalnych picków."""

    candidates = engine.filter_compatible_champions(
        ["Ahri"],
        ["Orianna", "Vi", "Jinx"]
    )

    assert set(candidates) == {
        "Vi",
        "Jinx"
    }


def test_compatible_picks(engine, partial_draft):
    """
    Blue posiada Ahri i Vi.

    Nie powinniśmy rekomendować kolejnego bohatera
    grającego wyłącznie na MID.
    """

    candidates = engine.get_compatible_picks(
        partial_draft,
        "blue"
    )

    assert "Orianna" not in candidates
    assert "Syndra" not in candidates

    assert "Gnar" in candidates


def test_compatible_bans(engine, partial_draft):
    """
    Red posiada Jinx i Nautilusa.

    Nie rekomendujemy banowania bohaterów grających
    wyłącznie na BOT lub SUP.
    """

    candidates = engine.get_compatible_bans(
        partial_draft,
        "blue"
    )

    assert "Caitlyn" not in candidates
    assert "Leona" not in candidates

    # Poppy nadal może zagrać na TOP lub JNG.
    assert "Poppy" in candidates

    assert "Orianna" in candidates


def test_planned_champion_protection(
    engine,
    partial_draft
):
    """Nie rekomendujemy banowania planowanych picków."""

    candidates = engine.get_compatible_bans(
        partial_draft,
        "blue",
        planned_champions=["Poppy", "Gnar"]
    )

    assert "Poppy" not in candidates
    assert "Gnar" not in candidates


def test_allowed_by_position(engine, partial_draft):
    """Sprawdza przygotowanie ograniczeń dla Draft Intent."""

    allowed = engine.get_allowed_by_position(
        partial_draft,
        "red"
    )

    assert set(allowed.keys()) == {
        "top",
        "jng",
        "mid"
    }

    assert "Poppy" in allowed["top"]
    assert "Poppy" in allowed["jng"]

    assert "Orianna" in allowed["mid"]
    assert "Orianna" not in allowed["top"]


def test_invalid_position(engine):
    """Sprawdza obsługę niepoprawnej pozycji."""

    with pytest.raises(ValueError):

        engine.get_champions_for_role("invalid")


def test_invalid_side(engine, draft):
    """Sprawdza obsługę niepoprawnej strony."""

    with pytest.raises(ValueError):

        engine.get_compatible_picks(
            draft,
            "green"
        )