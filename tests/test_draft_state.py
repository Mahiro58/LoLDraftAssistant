import pytest

from src.draft_state import DraftState, EMPTY


CHAMPIONS = [
    f"Champion{i}"
    for i in range(1, 31)
]


@pytest.fixture
def draft():

    return DraftState(CHAMPIONS)