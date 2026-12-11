from copy import deepcopy

from src.draft_state import POSITIONS, SIDES


class DraftPlan:
    """
    Przechowuje planowaną kompozycję drużyny.

    Plan jest niezależny od aktualnego stanu draftu.
    Zaplanowanie bohatera nie powoduje jego wybrania.

    Wykorzystuje RoleEngine do sprawdzania poprawności
    pozycji oraz zgodności kompozycji.
    """

    def __init__(self, role_engine, side="blue"):

        if side not in SIDES:
            raise ValueError(
                f"Niepoprawna drużyna: {side}"
            )

        self.role_engine = role_engine
        self.side = side
        self.positions = list(POSITIONS)

        # Preferowany bohater na każdej pozycji.
        self.plan = {
            position: None
            for position in self.positions
        }

        # Pozycje, których optymalizator nie powinien zmieniać.
        self.locked_positions = set()

    # ==================================================
    # WALIDACJA
    # ==================================================

    def validate_position(self, position):
        """Sprawdza poprawność wskazanej pozycji."""

        self.role_engine.validate_position(position)

    def validate_champion(self, champion, position):
        """
        Sprawdza, czy bohater jest znany i może
        występować na wskazanej pozycji.
        """

        self.validate_position(position)

        roles = self.role_engine.get_champion_roles(
            champion
        )

        if not roles:
            raise ValueError(
                f"Nieznany bohater: {champion}"
            )

        if position not in roles:
            raise ValueError(
                f"{champion} nie może grać na {position}"
            )

    # ==================================================
    # ZARZĄDZANIE PLANEM
    # ==================================================

    def set_champion(
        self,
        position,
        champion,
        locked=None
    ):
        """
        Ustawia preferowanego bohatera na pozycji.

        locked:
            True - blokuje preferencję.
            False - odblokowuje preferencję.
            None - zachowuje dotychczasową blokadę.

        Użytkownik może ręcznie zmieniać również
        zablokowane preferencje.
        """

        self.validate_champion(
            champion,
            position
        )

        # Jeden bohater nie może zajmować dwóch pozycji.
        for other_position, other_champion in (
            self.plan.items()
        ):

            if (
                other_position != position
                and other_champion == champion
            ):
                raise ValueError(
                    f"{champion} jest już zaplanowany "
                    f"na pozycji {other_position}"
                )

        self.plan[position] = champion

        if locked is True:
            self.locked_positions.add(position)

        elif locked is False:
            self.locked_positions.discard(position)

    def remove_champion(self, position):
        """
        Usuwa bohatera z planu oraz jego blokadę.
        """

        self.validate_position(position)

        self.plan[position] = None

        self.locked_positions.discard(position)

    def get_champion(self, position):
        """Zwraca preferowanego bohatera na pozycji."""

        self.validate_position(position)

        return self.plan[position]

    def get_plan(self):
        """
        Zwraca kopię całego planu.

        Zmiana zwróconego słownika nie wpływa
        na wewnętrzny stan obiektu.
        """

        return self.plan.copy()

    def get_planned_champions(self):
        """Zwraca wszystkich zaplanowanych bohaterów."""

        return [
            champion
            for champion in self.plan.values()
            if champion is not None
        ]

    def get_filled_positions(self):
        """Zwraca pozycje posiadające preferowanego bohatera."""

        return [
            position
            for position, champion in self.plan.items()
            if champion is not None
        ]

    def get_empty_positions(self):
        """Zwraca pozycje bez zaplanowanego bohatera."""

        return [
            position
            for position, champion in self.plan.items()
            if champion is None
        ]

    def is_empty(self):
        """Sprawdza, czy plan jest pusty."""

        return not self.get_planned_champions()

    def is_complete(self):
        """Sprawdza, czy zaplanowano wszystkie pozycje."""

        return len(
            self.get_planned_champions()
        ) == len(self.positions)

    def clear(self):
        """Usuwa cały plan wraz ze wszystkimi blokadami."""

        self.plan = {
            position: None
            for position in self.positions
        }

        self.locked_positions.clear()

    # ==================================================
    # BLOKOWANIE PREFERENCJI
    # ==================================================

    def lock_position(self, position):
        """
        Chroni preferowanego bohatera przed automatyczną
        zmianą przez przyszły CompositionOptimizer.
        """

        self.validate_position(position)

        if self.plan[position] is None:
            raise ValueError(
                "Nie można zablokować pustej pozycji"
            )

        self.locked_positions.add(position)

    def unlock_position(self, position):
        """Usuwa blokadę preferencji."""

        self.validate_position(position)

        self.locked_positions.discard(position)

    def is_locked(self, position):
        """Sprawdza, czy pozycja jest zablokowana."""

        self.validate_position(position)

        return position in self.locked_positions

    def get_locked_positions(self):
        """Zwraca zablokowane pozycje."""

        return [
            position
            for position in self.positions
            if position in self.locked_positions
        ]

    def get_locked_champions(self):
        """Zwraca bohaterów chronionych przed optymalizacją."""

        return [
            self.plan[position]
            for position in self.get_locked_positions()
        ]

    def get_locked_roles(self):
        """
        Zwraca przypisania zablokowanych bohaterów.

        Format zgodny z RoleEngine:
        {
            "Poppy": "jng",
            "Ahri": "mid"
        }
        """

        return {
            self.plan[position]: position
            for position in self.get_locked_positions()
        }

    def get_picked_locked_roles(self, draft):
        """
        Zwraca zablokowane przypisania wyłącznie
        bohaterów faktycznie wybranych przez nas.

        RoleEngine nie powinien otrzymywać blokad
        dotyczących bohaterów spoza aktualnej kompozycji.
        """

        own_picks = set(
            draft.get_team_picks(self.side)
        )

        return {
            champion: position
            for champion, position
            in self.get_locked_roles().items()
            if champion in own_picks
        }

    # ==================================================
    # ANALIZA AKTUALNEGO DRAFTU
    # ==================================================

    def get_champion_status(self, draft, position):
        """
        Określa aktualną dostępność planowanego bohatera.
        """

        self.validate_position(position)

        champion = self.plan[position]

        if champion is None:
            return "empty"

        opponent_side = (
            self.role_engine.get_opponent_side(
                self.side
            )
        )

        own_picks = draft.get_team_picks(
            self.side
        )

        enemy_picks = draft.get_team_picks(
            opponent_side
        )

        all_bans = (
            set(draft.get_team_bans("blue"))
            | set(draft.get_team_bans("red"))
        )

        if champion in own_picks:
            return "picked"

        if champion in enemy_picks:
            return "enemy_picked"

        if champion in all_bans:
            return "banned"

        if champion in draft.get_available_champions():
            return "available"

        return "unavailable"

    def get_available_planned_champions(self, draft):
        """
        Zwraca planowanych bohaterów, których nadal
        można wybrać.

        Lista będzie wykorzystywana przez BanEngine,
        aby nie rekomendować banowania własnych picków.
        """

        return [
            champion
            for position, champion in self.plan.items()
            if champion is not None
            and self.get_champion_status(
                draft,
                position
            ) == "available"
        ]

    def get_unavailable_planned_champions(self, draft):
        """
        Zwraca planowanych bohaterów, których nie
        można już wybrać.
        """

        return [
            champion
            for position, champion in self.plan.items()
            if champion is not None
            and self.get_champion_status(
                draft,
                position
            ) in (
                "banned",
                "enemy_picked",
                "unavailable"
            )
        ]

    # ==================================================
    # ZGODNOŚĆ PLANU Z AKTUALNĄ KOMPOZYCJĄ
    # ==================================================

    def get_possible_assignments(self):
        """
        Zwraca możliwe przypisania planowanych bohaterów.

        Każdy bohater jest przypisany do pozycji
        wskazanej przez użytkownika.
        """

        planned_champions = (
            self.get_planned_champions()
        )

        planned_roles = {
            champion: position
            for position, champion in self.plan.items()
            if champion is not None
        }

        return self.role_engine.get_possible_assignments(
            planned_champions,
            locked_roles=planned_roles
        )

    def is_valid(self):
        """Sprawdza poprawność planowanej kompozycji."""

        return bool(
            self.get_possible_assignments()
        )

    def is_compatible_with_draft(self, draft):
        """
        Sprawdza, czy aktualne picki oraz planowani
        bohaterowie mogą utworzyć wspólną kompozycję.

        Uwzględnia:
        - faktycznie wybranych bohaterów,
        - planowanych bohaterów,
        - dostępność bohaterów,
        - preferowane pozycje,
        - możliwość przesunięcia flex picków.
        """

        # Plan zawiera bohatera, którego nie można wybrać.
        if self.get_unavailable_planned_champions(draft):
            return False

        own_picks = draft.get_team_picks(
            self.side
        )

        planned_champions = (
            self.get_planned_champions()
        )

        # Bohater już wybrany i zaplanowany
        # nie powinien występować dwukrotnie.
        combined_champions = list(
            dict.fromkeys(
                own_picks + planned_champions
            )
        )

        planned_roles = {
            champion: position
            for position, champion in self.plan.items()
            if champion is not None
        }

        return self.role_engine.is_composition_valid(
            combined_champions,
            locked_roles=planned_roles
        )

    # ==================================================
    # PODSUMOWANIE PLANU
    # ==================================================

    def analyze(self, draft):
        """
        Zwraca pełne podsumowanie aktualnego planu.

        Wynik będzie wykorzystywany przez interfejs
        Streamlit oraz silniki rekomendacji.
        """

        positions = {}

        for position in self.positions:

            positions[position] = {
                "champion": self.plan[position],
                "locked": self.is_locked(position),
                "status": self.get_champion_status(
                    draft,
                    position
                )
            }

        return {
            "side": self.side,
            "positions": positions,
            "is_empty": self.is_empty(),
            "is_complete": self.is_complete(),
            "is_valid": self.is_valid(),
            "is_compatible": (
                self.is_compatible_with_draft(draft)
            ),
            "planned_champions": (
                self.get_planned_champions()
            ),
            "available_champions": (
                self.get_available_planned_champions(
                    draft
                )
            ),
            "unavailable_champions": (
                self.get_unavailable_planned_champions(
                    draft
                )
            ),
            "locked_champions": (
                self.get_locked_champions()
            )
        }

    # ==================================================
    # KOPIOWANIE I ZAPIS PLANU
    # ==================================================

    def clone(self):
        """
        Tworzy niezależną kopię planu.

        RoleEngine pozostaje współdzielony, ponieważ
        przechowuje konfigurację pozycji bohaterów.
        """

        cloned_plan = DraftPlan(
            role_engine=self.role_engine,
            side=self.side
        )

        cloned_plan.plan = deepcopy(self.plan)

        cloned_plan.locked_positions = (
            self.locked_positions.copy()
        )

        return cloned_plan

    def to_dict(self):
        """
        Zwraca plan w formacie umożliwiającym
        późniejszy zapis w JSON lub SQLite.
        """

        return {
            "side": self.side,
            "plan": self.get_plan(),
            "locked_positions": (
                self.get_locked_positions()
            )
        }

    @classmethod
    def from_dict(cls, role_engine, data):
        """
        Odtwarza plan z wcześniej zapisanego słownika.

        Korzysta z metod walidujących, aby nie
        wprowadzić niepoprawnej kompozycji.
        """

        draft_plan = cls(
            role_engine=role_engine,
            side=data["side"]
        )

        for position, champion in data["plan"].items():

            draft_plan.validate_position(position)

            if champion is not None:

                draft_plan.set_champion(
                    position,
                    champion
                )

        for position in data.get(
            "locked_positions",
            []
        ):

            draft_plan.lock_position(position)

        return draft_plan