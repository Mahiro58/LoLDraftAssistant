import pytest

from src.draft_state import DraftState, EMPTY


CHAMPIONS = [
    f"Champion{i}"
    for i in range(1, 31)
]


@pytest.fixture
def draft():

    return DraftState(CHAMPIONS)

def test_initial_state(draft):

    assert draft.current_step == 0

    assert not draft.is_finished()

    assert len(
        draft.get_available_champions()
    ) == 30

    assert all(
        value == EMPTY
        for value in draft.state.values()
    )

def test_first_ban(draft):

    action = draft.apply_action("Champion1")

    assert action["action"] == "ban"

    assert action["side"] == "blue"

    assert draft.state["blue_ban1"] == "Champion1"

    assert draft.current_step == 1

    assert len(
        draft.get_available_champions()
    ) == 29

def test_duplicate_champion(draft):

    draft.apply_action("Champion1")

    with pytest.raises(ValueError):

        draft.apply_action("Champion1")

    assert draft.current_step == 1

def test_unknown_champion(draft):

    with pytest.raises(ValueError):

        draft.apply_action("Unknown")

    assert draft.current_step == 0

def test_undo(draft):

    draft.apply_action("Champion1")

    draft.undo()

    assert draft.current_step == 0

    assert draft.state["blue_ban1"] == EMPTY

    assert "Champion1" in (
        draft.get_available_champions()
    )

def test_first_ban_phase(draft):

    for champion in CHAMPIONS[:6]:

        draft.apply_action(champion)

    assert draft.current_step == 6

    assert len(
        draft.get_team_bans("blue")
    ) == 3

    assert len(
        draft.get_team_bans("red")
    ) == 3

    next_action = draft.get_next_action()

    assert next_action["action"] == "pick"

    assert next_action["side"] == "blue"

    assert next_action["step"] == 7

def test_full_draft(draft):

    for champion in CHAMPIONS[:20]:

        draft.apply_action(champion)

    assert draft.is_finished()

    assert draft.current_step == 20

    assert draft.get_next_action() is None

    for side in ["blue", "red"]:

        assert len(
            draft.get_team_picks(side)
        ) == 5

        assert len(
            draft.get_team_bans(side)
        ) == 5

    assert len(
        draft.get_available_champions()
    ) == 10

    with pytest.raises(ValueError):

        draft.apply_action("Champion21")

def test_red_first_pick():

    draft = DraftState(
        CHAMPIONS,
        blue_first_pick=False
    )

    assert draft.get_next_action()["side"] == "red"

    for champion in CHAMPIONS[:6]:

        draft.apply_action(champion)

    next_action = draft.get_next_action()

    assert next_action["action"] == "pick"

    assert next_action["side"] == "red"

def test_reset(draft):

    draft.apply_action("Champion1")

    draft.apply_action("Champion2")

    draft.reset()

    assert draft.current_step == 0

    assert len(draft.history) == 0

    assert len(
        draft.get_available_champions()
    ) == 30

def test_clone(draft):

    draft.apply_action("Champion1")

    cloned_draft = draft.clone()

    cloned_draft.apply_action("Champion2")

    assert draft.current_step == 1

    assert cloned_draft.current_step == 2

    assert draft.state["red_ban1"] == EMPTY

    assert (
        cloned_draft.state["red_ban1"]
        == "Champion2"
    )

def test_model_input(draft):

    for champion in CHAMPIONS[:6]:

        draft.apply_action(champion)

    win_input = draft.to_win_input()

    action_input = draft.to_action_input()

    assert win_input["step"] == 6

    assert action_input["step"] == 7

    assert action_input["side"] == "blue"

    assert len(win_input) == 22

    assert len(action_input) == 23

