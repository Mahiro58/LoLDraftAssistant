import pytest
import numpy as np

from src.model_manager import ModelManager


@pytest.fixture(scope="module")
def manager():

    return ModelManager()


@pytest.fixture
def draft(manager):

    return manager.create_draft()

def test_model_loading(manager):

    assert manager.win_model is not None

    assert manager.pick_model is not None

    assert manager.ban_model is not None

    assert len(manager.champions) == 173

def test_ban_prediction(manager, draft):

    predictions = manager.predict_ban(draft)

    assert len(predictions) == 10

    assert all(

        0 <= item["probability"] <= 1

        for item in predictions

    )

def test_pick_prediction(manager, draft):

    for _ in range(6):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    predictions = manager.predict_pick(draft)

    assert len(predictions) == 10

    assert draft.current_step == 6

def test_unavailable_champions(manager, draft):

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

    with pytest.raises(ValueError):

        manager.predict_pick(draft)

def test_automatic_prediction(manager, draft):

    predictions = manager.predict_next_action(draft)

    expected = manager.predict_ban(draft)

    assert predictions == expected

    for _ in range(6):

        champion = draft.get_available_champions()[0]

        draft.apply_action(champion)

    predictions = manager.predict_next_action(draft)

    expected = manager.predict_pick(draft)

    assert predictions == expected

def test_win_features(manager, draft):

    features = manager.prepare_win_features(draft)

    assert features.shape == (1, 692)

def test_win_prediction(manager, draft):

    probabilities = manager.predict_win(draft)

    assert 0 <= probabilities["blue"] <= 1

    assert 0 <= probabilities["red"] <= 1

    assert np.isclose(

        probabilities["blue"]
        + probabilities["red"],

        1.0

    )

def test_full_draft_prediction(manager, draft):

    while not draft.is_finished():

        predictions = manager.predict_next_action(
            draft
        )

        assert len(predictions) > 0

        champion = predictions[0]["champion"]

        draft.apply_action(champion)

        probabilities = manager.predict_win(
            draft
        )

        assert np.isclose(

            probabilities["blue"]
            + probabilities["red"],

            1.0

        )

    assert draft.current_step == 20

    assert len(draft.get_team_picks("blue")) == 5

    assert len(draft.get_team_picks("red")) == 5

    assert manager.predict_next_action(draft) == []

def test_win_notebook_consistency(manager):

    from pathlib import Path

    import joblib

    root = Path(__file__).resolve().parent.parent

    datasets = joblib.load(

        root / "data/processed/prepared_datasets.joblib"

    )

    row = datasets["test_win"].iloc[20]

    draft = manager.create_draft(

        blue_first_pick=bool(row["blue_first_pick"])

    )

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

    for column in manager.win_bundle[
        "stat_feature_columns"
    ]:

        assert np.isclose(

            actual_statistics[column],

            expected_statistics.iloc[0][column]

        )