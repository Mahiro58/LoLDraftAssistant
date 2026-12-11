import pytest

from src.model_manager import ModelManager
from src.pick_engine import PickEngine
from src.draft_plan import DraftPlan


@pytest.fixture(scope="module")
def manager():

    return ModelManager()


@pytest.fixture(scope="module")
def engine(manager):

    return PickEngine(manager)


@pytest.fixture
def draft(manager):

    draft = manager.create_draft()

    protected = {
        "Ahri",
        "Vi",
        "Gnar",
        "Jinx",
        "Nautilus"
    }

    bans = [
        champion
        for champion in draft.get_available_champions()
        if champion not in protected
    ][:6]

    for champion in bans:

        draft.apply_action(champion)

    return draft


def test_real_recommendations(engine, draft):

    results = engine.recommend(
        draft,
        "blue",
        top_k=5
    )

    assert len(results) == 5

    for result in results:

        assert 0 <= result["score"] <= 100

        assert 0 <= result["pick_probability"] <= 1

        assert 0 <= result["win_probability"] <= 1


def test_real_plan(engine, draft, manager):

    plan = DraftPlan(
        manager.role_engine,
        side="blue"
    )

    plan.set_champion(
        "mid",
        "Ahri",
        locked=True
    )

    results = engine.recommend_for_position(
        draft,
        "blue",
        "mid",
        plan=plan,
        top_k=200
    )

    ahri = next(
        item
        for item in results
        if item["champion"] == "Ahri"
    )

    assert ahri["components"]["plan"]["preferred"]

    assert ahri["components"]["plan"]["locked"]


def test_real_unavailable(engine, draft):

    results = engine.recommend(
        draft,
        "blue",
        top_k=200
    )

    unavailable = draft.get_unavailable_champions()

    for item in results:

        assert item["champion"] not in unavailable


def test_real_role_compatibility(
    engine,
    draft,
    manager
):

    results = engine.recommend(
        draft,
        "blue",
        top_k=20
    )

    for item in results:

        roles = manager.role_engine.get_candidate_roles(
            draft.get_team_picks("blue"),
            item["champion"]
        )

        assert item["position"] in roles


def test_real_draft_not_modified(engine, draft):

    original_state = draft.state.copy()

    original_history = draft.history.copy()

    original_step = draft.current_step

    engine.recommend(
        draft,
        "blue",
        top_k=5
    )

    assert draft.state == original_state

    assert draft.history == original_history

    assert draft.current_step == original_step