from pathlib import Path

import joblib
import pytest
import numpy as np

from src.model_manager import ModelManager
from src.draft_intent import DraftIntentPredictor


# ==================================================
# FIXTURES - PRZYGOTOWANIE ŚRODOWISKA TESTOWEGO
# ==================================================

@pytest.fixture(scope="module")
def manager():
    """
    Wczytuje wszystkie modele tylko raz dla całego
    modułu testowego.
    """

    return ModelManager()


@pytest.fixture
def draft(manager):
    """
    Tworzy nowy draft przed każdym testem.

    Dzięki temu zmiany wykonane w jednym teście
    nie wpływają na pozostałe testy.
    """

    return manager.create_draft()


# ==================================================
# TESTY WCZYTYWANIA I KONFIGURACJI MODELI
# ==================================================

def test_model_loading(manager):
    """Sprawdza poprawność wczytania wszystkich modeli."""

    assert manager.win_model is not None
    assert manager.pick_model is not None
    assert manager.ban_model is not None

    assert isinstance(
        manager.draft_intent,
        DraftIntentPredictor
    )

    assert len(manager.champions) == 173


def test_model_info(manager):
    """Sprawdza dostępność informacji o czterech modelach."""

    info = manager.get_model_info()

    assert set(info.keys()) == {
        "win",
        "pick",
        "ban",
        "intent"
    }

    for model_info in info.values():
        assert model_info["name"]

    assert len(info["intent"]["early_models"]) == 5
    assert len(info["intent"]["late_models"]) == 5


def test_model_champion_consistency(manager):
    """
    Sprawdza, czy Draft Intent korzysta z tej samej
    listy bohaterów co pozostałe modele.
    """

    assert set(manager.champions) == set(
        manager.draft_intent.champions
    )


def test_model_role_consistency(manager):
    """
    Sprawdza zgodność przypisania bohaterów do pozycji.
    """

    assert manager.champion_roles == (
        manager.draft_intent.champion_roles
    )


# ==================================================
# TESTY PICK PREDICTOR I BAN PREDICTOR
# ==================================================

def test_ban_prediction(manager, draft):
    """Sprawdza podstawową predykcję bana."""

    predictions = manager.predict_ban(draft)

    assert len(predictions) == 10

    assert all(
        0 <= item["probability"] <= 1
        for item in predictions
    )


def test_pick_prediction(manager, draft):
    """Sprawdza predykcję po pierwszej fazie banowania."""

    for _ in range(6):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    predictions = manager.predict_pick(draft)

    assert len(predictions) == 10
    assert draft.current_step == 6


def test_unavailable_champions(manager, draft):
    """Sprawdza wykluczanie niedostępnych bohaterów."""

    draft.apply_action("Orianna")

    predictions = manager.predict_ban(
        draft,
        top_k=200
    )

    predicted_champions = {
        item["champion"]
        for item in predictions
    }

    assert "Orianna" not in predicted_champions


def test_probability_sum(manager, draft):
    """Sprawdza normalizację prawdopodobieństw."""

    predictions = manager.predict_ban(
        draft,
        top_k=200
    )

    total = sum(
        item["probability"]
        for item in predictions
    )

    assert np.isclose(total, 1.0)


def test_invalid_action(manager, draft):
    """
    Pick Predictor nie powinien działać, jeżeli
    aktualny ruch jest banem.
    """

    with pytest.raises(ValueError):

        manager.predict_pick(draft)


def test_automatic_prediction(manager, draft):
    """
    Sprawdza automatyczne przełączanie pomiędzy
    Pick Predictor i Ban Predictor.
    """

    predictions = manager.predict_next_action(draft)

    expected = manager.predict_ban(draft)

    assert predictions == expected

    for _ in range(6):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    predictions = manager.predict_next_action(draft)

    expected = manager.predict_pick(draft)

    assert predictions == expected


# ==================================================
# TESTY WIN PREDICTOR
# ==================================================

def test_win_features(manager, draft):
    """Sprawdza liczbę cech wejściowych Win Predictor."""

    features = manager.prepare_win_features(draft)

    assert features.shape == (1, 692)


def test_win_prediction(manager, draft):
    """Sprawdza poprawność prawdopodobieństw zwycięstwa."""

    probabilities = manager.predict_win(draft)

    assert 0 <= probabilities["blue"] <= 1
    assert 0 <= probabilities["red"] <= 1

    assert np.isclose(
        probabilities["blue"]
        + probabilities["red"],
        1.0
    )


def test_win_notebook_consistency(manager):
    """
    Porównuje cechy statystyczne obliczone w aplikacji
    z cechami przygotowanymi podczas pracy w notebooku.

    Pozwala wykryć różnice w przygotowaniu danych
    treningowych oraz danych używanych do predykcji.
    """

    root = Path(__file__).resolve().parent.parent

    datasets = joblib.load(
        root / "data/processed/prepared_datasets.joblib"
    )

    row = datasets["test_win"].iloc[20]

    draft = manager.create_draft(
        blue_first_pick=bool(row["blue_first_pick"])
    )

    # Odtwarzamy historyczny draft akcja po akcji.
    for _ in range(int(row["step"])):

        action = draft.get_next_action()

        champion = row[action["column"]]

        draft.apply_action(champion)

    expected_statistics = datasets[
        "test_stat_features"
    ]

    expected_statistics = expected_statistics[
        (expected_statistics["gameid"] == row["gameid"])
        &
        (expected_statistics["step"] == row["step"])
    ]

    assert len(expected_statistics) == 1

    actual_statistics = (
        manager.champion_statistics
        .calculate_draft_features(draft)
    )

    # Porównujemy każdą cechę statystyczną osobno.
    for column in manager.win_bundle[
        "stat_feature_columns"
    ]:

        assert np.isclose(
            actual_statistics[column],
            expected_statistics.iloc[0][column]
        )


# ==================================================
# TESTY DRAFT INTENT PREDICTOR
# ==================================================

def test_position_intent_prediction(manager, draft):
    """
    Sprawdza predykcję przyszłych picków na jednej
    pozycji jeszcze przed rozpoczęciem draftu.
    """

    predictions = manager.predict_position_intent(
        draft=draft,
        side="red",
        position="jng",
        top_k=5
    )

    assert len(predictions) == 5

    for item in predictions:

        assert item["position"] == "jng"
        assert item["side"] == "red"
        assert 0 <= item["probability"] <= 1


def test_team_intent_prediction(manager, draft):
    """Sprawdza analizę wszystkich pięciu pozycji."""

    predictions = manager.predict_team_intent(
        draft=draft,
        side="red",
        top_k=5
    )

    assert set(predictions.keys()) == {
        "top",
        "jng",
        "mid",
        "bot",
        "sup"
    }

    for position_predictions in predictions.values():

        assert len(position_predictions) == 5


def test_opponent_intent_prediction(manager, draft):
    """Sprawdza automatyczne wybranie strony przeciwnika."""

    predictions = manager.predict_opponent_intent(
        draft=draft,
        own_side="blue",
        top_k=5
    )

    for position_predictions in predictions.values():

        for item in position_predictions:

            assert item["side"] == "red"


def test_opponent_intent_red_side(manager, draft):
    """
    Sprawdza analizę przeciwnika, kiedy użytkownik
    znajduje się po stronie Red.
    """

    predictions = manager.predict_opponent_intent(
        draft=draft,
        own_side="red",
        top_k=5
    )

    for position_predictions in predictions.values():

        for item in position_predictions:

            assert item["side"] == "blue"


def test_intent_unavailable_champions(manager, draft):
    """
    Sprawdza, czy Draft Intent nie przewiduje bohaterów
    już zbanowanych lub wybranych.
    """

    for _ in range(8):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    unavailable = draft.get_unavailable_champions()

    predictions = manager.predict_opponent_intent(
        draft=draft,
        own_side="blue",
        top_k=200
    )

    for position_predictions in predictions.values():

        predicted_champions = {
            item["champion"]
            for item in position_predictions
        }

        assert not predicted_champions.intersection(
            unavailable
        )


def test_intent_allowed_champions(manager, draft):
    """
    Sprawdza przekazywanie dodatkowych ograniczeń
    do Draft Intent Predictor.
    """

    allowed = {
        "Ahri",
        "Orianna",
        "Syndra"
    }

    predictions = manager.predict_position_intent(
        draft=draft,
        side="red",
        position="mid",
        top_k=10,
        allowed_champions=allowed
    )

    predicted_champions = {
        item["champion"]
        for item in predictions
    }

    assert predicted_champions == allowed


def test_intent_selected_positions(manager, draft):
    """
    Sprawdza analizowanie wyłącznie wskazanych pozycji.

    Funkcja będzie potrzebna po określeniu, które
    pozycje przeciwnika zostały już zajęte.
    """

    predictions = manager.predict_opponent_intent(
        draft=draft,
        own_side="blue",
        positions=["top", "mid"]
    )

    assert set(predictions.keys()) == {
        "top",
        "mid"
    }


def test_intent_allowed_by_position(manager, draft):
    """
    Sprawdza przekazywanie różnych ograniczeń
    dla poszczególnych pozycji.
    """

    predictions = manager.predict_team_intent(
        draft=draft,
        side="red",
        positions=["mid", "sup"],
        top_k=10,
        allowed_by_position={
            "mid": {"Ahri", "Orianna"},
            "sup": {"Nautilus", "Leona"}
        }
    )

    mid_champions = {
        item["champion"]
        for item in predictions["mid"]
    }

    sup_champions = {
        item["champion"]
        for item in predictions["sup"]
    }

    assert mid_champions == {
        "Ahri",
        "Orianna"
    }

    assert sup_champions == {
        "Nautilus",
        "Leona"
    }


def test_intent_probability_sum(manager, draft):
    """
    Sprawdza, czy pełny rozkład prawdopodobieństw
    dla każdej pozycji sumuje się do 1.
    """

    predictions = manager.predict_team_intent(
        draft=draft,
        side="red",
        top_k=200
    )

    for position_predictions in predictions.values():

        total = sum(
            item["probability"]
            for item in position_predictions
        )

        assert np.isclose(total, 1.0)


def test_intent_phase_transition(manager, draft):
    """
    Sprawdza przejście z modeli pierwszej fazy
    banowania do modeli dalszej części draftu.
    """

    for _ in range(6):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    # Po sześciu banach nadal korzystamy z Early Intent.
    early_predictions = manager.predict_position_intent(
        draft=draft,
        side="red",
        position="top"
    )

    assert early_predictions[0]["model"] == (
        "Own Bans Only"
    )

    # Wykonujemy pierwszy pick.
    champion = draft.get_available_champions()[0]

    draft.apply_action(champion)

    assert draft.current_step == 7

    # Po pierwszym picku TOP korzysta z Early Transfer.
    late_predictions = manager.predict_position_intent(
        draft=draft,
        side="red",
        position="top"
    )

    assert late_predictions[0]["model"] == (
        "Early Intent Transfer"
    )


def test_intent_direct_consistency(manager, draft):
    """
    Sprawdza, czy ModelManager poprawnie przekazuje
    parametry do DraftIntentPredictor.

    Oba wywołania powinny zwrócić identyczne wyniki.
    """

    manager_predictions = manager.predict_opponent_intent(
        draft=draft,
        own_side="blue",
        top_k=5
    )

    direct_predictions = (
        manager.draft_intent.predict_opponent(
            draft=draft,
            own_side="blue",
            top_k=5
        )
    )

    assert manager_predictions == direct_predictions


def test_intent_does_not_modify_draft(manager, draft):
    """Sprawdza, czy predykcja nie zmienia stanu draftu."""

    original_state = draft.state.copy()
    original_history = draft.history.copy()
    original_step = draft.current_step

    manager.predict_opponent_intent(
        draft=draft,
        own_side="blue"
    )

    assert draft.state == original_state
    assert draft.history == original_history
    assert draft.current_step == original_step


# ==================================================
# TEST INTEGRACYJNY PEŁNEGO DRAFTU
# ==================================================

def test_full_draft_prediction(manager, draft):
    """
    Symuluje cały draft, sprawdzając współpracę
    wszystkich czterech modułów predykcyjnych.

    Nie jest to jeszcze właściwy symulator strategiczny.
    Test sprawdza poprawność techniczną integracji.
    """

    while not draft.is_finished():

        # Predykcja aktualnego ruchu.
        predictions = manager.predict_next_action(
            draft
        )

        assert len(predictions) > 0

        # Wybieramy najbardziej prawdopodobnego bohatera.
        champion = predictions[0]["champion"]

        draft.apply_action(champion)

        # Aktualizacja przewidywanego wyniku meczu.
        probabilities = manager.predict_win(
            draft
        )

        assert np.isclose(
            probabilities["blue"]
            + probabilities["red"],
            1.0
        )

        # Aktualizacja potencjalnych picków przeciwnika.
        if not draft.is_finished():

            intent_predictions = (
                manager.predict_opponent_intent(
                    draft=draft,
                    own_side="blue",
                    top_k=5
                )
            )

            unavailable = draft.get_unavailable_champions()

            for position_predictions in (
                intent_predictions.values()
            ):

                for item in position_predictions:

                    assert item["champion"] not in unavailable

    # Kontrola końcowego stanu draftu.
    assert draft.current_step == 20

    assert len(draft.get_team_picks("blue")) == 5
    assert len(draft.get_team_picks("red")) == 5

    assert len(draft.get_team_bans("blue")) == 5
    assert len(draft.get_team_bans("red")) == 5

    assert manager.predict_next_action(draft) == []

    # Po zakończeniu draftu nie ma przyszłych picków.
    final_intent = manager.predict_opponent_intent(
        draft=draft,
        own_side="blue"
    )

    assert all(
        predictions == []
        for predictions in final_intent.values()
    )