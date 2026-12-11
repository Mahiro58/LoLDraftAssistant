import pytest

from src.draft_state import DraftState
from src.draft_intent import DraftIntentPredictor


@pytest.fixture(scope="module")
def predictor():
    """
    Wczytuje model tylko raz dla całego modułu testowego.
    """

    return DraftIntentPredictor()


@pytest.fixture
def draft(predictor):
    """
    Tworzy nowy, pusty draft przed każdym testem.
    """

    return DraftState(
        champions=predictor.champions,
        blue_first_pick=True
    )


def test_model_loading(predictor):
    """Sprawdza poprawność wczytania modelu."""

    assert len(predictor.positions) == 5
    assert len(predictor.champions) == 173

    assert predictor.model_name == (
        "Hybrid Draft Intent Predictor"
    )


def test_initial_phase(predictor, draft):
    """Pusty draft powinien znajdować się w fazie Early."""

    assert predictor.get_phase(draft) == "early"


def test_feature_columns(predictor, draft):
    """Sprawdza zgodność liczby i nazw cech."""

    features = predictor.prepare_features(draft, "blue")

    assert features.shape == (1, 23)

    assert list(features.columns) == (
        predictor.feature_columns
    )


def test_blue_perspective(predictor, draft):
    """Sprawdza perspektywę drużyny niebieskiej."""

    draft.apply_action("Jayce")
    draft.apply_action("Nocturne")

    features = predictor.prepare_features(draft, "blue")

    assert features.iloc[0]["own_ban1"] == "Jayce"
    assert features.iloc[0]["enemy_ban1"] == "Nocturne"
    assert features.iloc[0]["own_first_pick"] == 1


def test_red_perspective(predictor, draft):
    """Sprawdza odwrócenie perspektywy dla czerwonych."""

    draft.apply_action("Jayce")
    draft.apply_action("Nocturne")

    features = predictor.prepare_features(draft, "red")

    assert features.iloc[0]["own_ban1"] == "Nocturne"
    assert features.iloc[0]["enemy_ban1"] == "Jayce"
    assert features.iloc[0]["own_first_pick"] == 0


def test_early_model_selection(predictor, draft):
    """Sprawdza wybór modeli we wczesnej fazie."""

    assert predictor.get_selected_model_name(
        draft, "top"
    ) == "Own Bans Only"

    assert predictor.get_selected_model_name(
        draft, "bot"
    ) == "Popularity Baseline"


def test_predict_position(predictor, draft):
    """Sprawdza predykcję dla jednej pozycji."""

    predictions = predictor.predict_position(
        draft,
        side="red",
        position="mid",
        top_k=5
    )

    assert len(predictions) == 5

    for prediction in predictions:

        assert prediction["position"] == "mid"
        assert prediction["side"] == "red"

        assert 0 <= prediction["probability"] <= 1


def test_predict_team(predictor, draft):
    """Sprawdza predykcję wszystkich pięciu pozycji."""

    predictions = predictor.predict_team(
        draft,
        side="red",
        top_k=5
    )

    assert set(predictions.keys()) == {
        "top", "jng", "mid", "bot", "sup"
    }

    for position in predictions:

        assert len(predictions[position]) == 5


def test_predict_opponent(predictor, draft):
    """Sprawdza automatyczny wybór strony przeciwnika."""

    predictions = predictor.predict_opponent(
        draft,
        own_side="blue",
        top_k=5
    )

    for position_predictions in predictions.values():

        for prediction in position_predictions:

            assert prediction["side"] == "red"


def test_unavailable_champion(predictor, draft):
    """Zbanowany bohater nie może pojawić się w predykcji."""

    draft.apply_action("Orianna")

    predictions = predictor.predict_position(
        draft,
        side="red",
        position="mid",
        top_k=200
    )

    champions = {
        prediction["champion"]
        for prediction in predictions
    }

    assert "Orianna" not in champions


def test_probability_normalization(predictor, draft):
    """Suma pełnego rozkładu powinna wynosić 1."""

    predictions = predictor.predict_position(
        draft,
        side="red",
        position="mid",
        top_k=200
    )

    probability_sum = sum(
        prediction["probability"]
        for prediction in predictions
    )

    assert probability_sum == pytest.approx(1.0)


def test_prediction_order(predictor, draft):
    """Wyniki powinny być posortowane malejąco."""

    predictions = predictor.predict_position(
        draft,
        side="red",
        position="jng",
        top_k=10
    )

    probabilities = [
        prediction["probability"]
        for prediction in predictions
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True
    )


def test_late_phase(predictor, draft):
    """Sprawdza przejście do późniejszej fazy draftu."""

    champions = [
        "Jayce",
        "Nocturne",
        "Ezreal",
        "Vladimir",
        "Syndra",
        "Orianna",
        "Wukong"
    ]

    for champion in champions:
        draft.apply_action(champion)

    assert draft.current_step == 7

    assert predictor.get_phase(draft) == "late"


def test_late_model_selection(predictor, draft):
    """Sprawdza konfigurację modeli późnej fazy."""

    for champion in predictor.champions[:7]:
        draft.apply_action(champion)

    assert predictor.get_selected_model_name(
        draft, "top"
    ) == "Early Intent Transfer"

    assert predictor.get_selected_model_name(
        draft, "sup"
    ) == "Early Intent Transfer"

    assert predictor.get_selected_model_name(
        draft, "jng"
    ) == "Popularity Baseline"


def test_late_prediction(predictor, draft):
    """Sprawdza działanie predykcji po pierwszym picku."""

    for champion in predictor.champions[:7]:
        draft.apply_action(champion)

    predictions = predictor.predict_team(
        draft,
        side="red",
        top_k=5
    )

    unavailable = draft.get_unavailable_champions()

    for position_predictions in predictions.values():

        for prediction in position_predictions:

            assert prediction["champion"] not in unavailable


def test_invalid_position(predictor, draft):
    """Niepoprawna pozycja powinna powodować wyjątek."""

    with pytest.raises(ValueError):

        predictor.predict_position(
            draft,
            side="red",
            position="invalid"
        )


def test_invalid_side(predictor, draft):
    """Niepoprawna drużyna powinna powodować wyjątek."""

    with pytest.raises(ValueError):

        predictor.predict_team(
            draft,
            side="invalid"
        )


def test_invalid_top_k(predictor, draft):
    """Liczba wyników musi być większa od zera."""

    with pytest.raises(ValueError):

        predictor.predict_position(
            draft,
            side="red",
            position="mid",
            top_k=0
        )


def test_finished_draft(predictor, draft):
    """Zakończony draft nie wymaga kolejnych predykcji."""

    for champion in predictor.champions[:20]:
        draft.apply_action(champion)

    assert draft.is_finished()

    assert predictor.get_phase(draft) == "finished"

    predictions = predictor.predict_team(
        draft,
        side="red"
    )

    assert all(
        len(items) == 0
        for items in predictions.values()
    )


def test_prediction_does_not_modify_draft(predictor, draft):
    """Predykcja nie może zmieniać rzeczywistego draftu."""

    original_state = draft.state.copy()
    original_step = draft.current_step

    predictor.predict_opponent(
        draft,
        own_side="blue"
    )

    assert draft.state == original_state
    assert draft.current_step == original_step