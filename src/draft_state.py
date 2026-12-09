from copy import deepcopy


EMPTY = "EMPTY"

POSITIONS = [
    "top",
    "jng",
    "mid",
    "bot",
    "sup"
]

SIDES = ["blue", "red"]

DRAFT_ORDER = [
    ("ban", "A", 1),
    ("ban", "B", 1),
    ("ban", "A", 2),
    ("ban", "B", 2),
    ("ban", "A", 3),
    ("ban", "B", 3),

    ("pick", "A", 1),
    ("pick", "B", 1),
    ("pick", "B", 2),
    ("pick", "A", 2),
    ("pick", "A", 3),
    ("pick", "B", 3),

    ("ban", "B", 4),
    ("ban", "A", 4),
    ("ban", "B", 5),
    ("ban", "A", 5),

    ("pick", "B", 4),
    ("pick", "A", 4),
    ("pick", "A", 5),
    ("pick", "B", 5)
]

PICK_COLUMNS = [
    f"{side}_pick{i}"
    for side in SIDES
    for i in range(1, 6)
]

BAN_COLUMNS = [
    f"{side}_ban{i}"
    for side in SIDES
    for i in range(1, 6)
]

DRAFT_COLUMNS = PICK_COLUMNS + BAN_COLUMNS

class DraftState:

    def __init__(
        self,
        champions,
        blue_first_pick=True
    ):

        self.champions = sorted(set(champions))

        self.blue_first_pick = bool(
            blue_first_pick
        )

        self.state = {
            column: EMPTY
            for column in DRAFT_COLUMNS
        }

        self.history = []

        self.current_step = 0

    def is_finished(self):

        return self.current_step >= len(
            DRAFT_ORDER
        )

    def get_side_mapping(self):

        if self.blue_first_pick:

            return {
                "A": "blue",
                "B": "red"
            }

        return {
            "A": "red",
            "B": "blue"
        }

    def get_next_action(self):

        if self.is_finished():

            return None

        action, team, number = DRAFT_ORDER[
            self.current_step
        ]

        side = self.get_side_mapping()[team]

        return {
            "step": self.current_step + 1,
            "action": action,
            "side": side,
            "number": number,
            "column": f"{side}_{action}{number}"
        }

    def get_unavailable_champions(self):

        return {
            champion
            for champion in self.state.values()
            if champion != EMPTY
        }

    def get_available_champions(self):

        unavailable = (
            self.get_unavailable_champions()
        )

        return sorted(
            set(self.champions) - unavailable
        )

    def get_team_picks(self, side):

        if side not in SIDES:

            raise ValueError(
                "Niepoprawna drużyna"
            )

        return [

            self.state[f"{side}_pick{i}"]

            for i in range(1, 6)

            if self.state[f"{side}_pick{i}"] != EMPTY

        ]

    def get_team_bans(self, side):

        if side not in SIDES:

            raise ValueError(
                "Niepoprawna drużyna"
            )

        return [

            self.state[f"{side}_ban{i}"]

            for i in range(1, 6)

            if self.state[f"{side}_ban{i}"] != EMPTY

        ]

    def apply_action(self, champion):

        if self.is_finished():

            raise ValueError(
                "Draft został zakończony"
            )

        if champion not in self.champions:

            raise ValueError(
                f"Nieznany bohater: {champion}"
            )

        if champion in self.get_unavailable_champions():

            raise ValueError(
                f"Bohater {champion} jest niedostępny"
            )

        next_action = self.get_next_action()

        column = next_action["column"]

        self.state[column] = champion

        event = {
            **next_action,
            "champion": champion
        }

        self.history.append(event)

        self.current_step += 1

        return event.copy()

    def undo(self):

        if not self.history:

            return None

        last_action = self.history.pop()

        column = last_action["column"]

        self.state[column] = EMPTY

        self.current_step -= 1

        return last_action

    def reset(self, blue_first_pick=None):

        if blue_first_pick is not None:

            self.blue_first_pick = bool(
                blue_first_pick
            )

        self.state = {
            column: EMPTY
            for column in DRAFT_COLUMNS
        }

        self.history.clear()

        self.current_step = 0

    def clone(self):

        return deepcopy(self)

    def to_win_input(self):

        return {

            "step": self.current_step,

            "blue_first_pick": int(
                self.blue_first_pick
            ),

            **self.state

        }

    def to_action_input(self):

        next_action = self.get_next_action()

        if next_action is None:

            raise ValueError(
                "Draft został zakończony"
            )

        return {

            "step": next_action["step"],

            "side": next_action["side"],

            "blue_first_pick": int(
                self.blue_first_pick
            ),

            **self.state

        }

