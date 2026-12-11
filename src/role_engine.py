from src.draft_state import POSITIONS, SIDES


class RoleEngine:
    """
    Silnik odpowiedzialny za analizowanie pozycji bohaterów
    oraz poprawności kompozycji drużyny.

    Wykorzystuje historyczne dane o pozycjach bohaterów
    przygotowane podczas analizy danych treningowych.

    Obsługuje flex picki poprzez analizowanie wszystkich
    możliwych przypisań bohaterów do pozycji.
    """

    def __init__(self, champion_roles):
        """
        Przyjmuje słownik pozycji bohaterów.

        Przykład:
        {
            "Ahri": ["mid"],
            "Jinx": ["bot"],
            "Poppy": ["top", "jng", "sup"]
        }
        """

        self.positions = list(POSITIONS)

        # Usuwamy powtarzające się i niepoprawne pozycje.
        self.champion_roles = {
            champion: [
                position
                for position in self.positions
                if position in roles
            ]
            for champion, roles in champion_roles.items()
        }

    # ==================================================
    # INFORMACJE O BOHATERACH
    # ==================================================

    def get_champion_roles(self, champion):
        """
        Zwraca wszystkie znane pozycje bohatera.

        Jeżeli bohater nie występował w danych treningowych,
        zwracamy pustą listę.
        """

        return self.champion_roles.get(
            champion, []
        ).copy()

    def is_flex_pick(self, champion):
        """
        Sprawdza, czy bohater może grać na więcej
        niż jednej pozycji.
        """

        return len(
            self.get_champion_roles(champion)
        ) > 1

    def get_champions_for_role(self, position):
        """
        Zwraca wszystkich bohaterów przypisanych
        do wskazanej pozycji.
        """

        self.validate_position(position)

        return sorted([
            champion
            for champion, roles
            in self.champion_roles.items()
            if position in roles
        ])

    # ==================================================
    # WALIDACJA
    # ==================================================

    def validate_position(self, position):
        """Sprawdza poprawność pozycji."""

        if position not in self.positions:
            raise ValueError(
                f"Niepoprawna pozycja: {position}"
            )

    def validate_side(self, side):
        """Sprawdza poprawność strony draftu."""

        if side not in SIDES:
            raise ValueError(
                f"Niepoprawna drużyna: {side}"
            )

    def get_opponent_side(self, side):
        """Zwraca przeciwną stronę draftu."""

        self.validate_side(side)

        return "red" if side == "blue" else "blue"

    # ==================================================
    # ALGORYTM BACKTRACKING
    # ==================================================

    def get_possible_assignments(
        self,
        champions,
        locked_roles=None
    ):
        """
        Zwraca wszystkie poprawne przypisania bohaterów
        do różnych pozycji.

        locked_roles pozwala wymusić konkretną pozycję
        wybranego bohatera.

        Przykład:
            locked_roles = {"Poppy": "jng"}

        Wynik:
        [
            {"top": "Poppy", "mid": "Ahri"},
            {"jng": "Poppy", "mid": "Ahri"},
            {"sup": "Poppy", "mid": "Ahri"}
        ]

        Każdy słownik reprezentuje jedno możliwe
        ustawienie drużyny.
        """

        champions = list(champions)

        if locked_roles is None:
            locked_roles = {}

        # Drużyna nie może posiadać więcej niż 5 bohaterów.
        if len(champions) > len(self.positions):
            return []

        # Ten sam bohater nie może wystąpić dwukrotnie.
        if len(champions) != len(set(champions)):
            return []

        # Sprawdzenie poprawności wymuszonych pozycji.
        for champion, position in locked_roles.items():

            self.validate_position(position)

            if champion not in champions:
                raise ValueError(
                    f"{champion} nie należy do kompozycji"
                )

            if position not in self.get_champion_roles(
                champion
            ):
                return []

        # Przygotowanie dostępnych pozycji każdego bohatera.
        available_roles = {}

        for champion in champions:

            roles = self.get_champion_roles(champion)

            if champion in locked_roles:
                roles = [locked_roles[champion]]

            # Nie możemy określić poprawnej kompozycji,
            # jeżeli bohater nie posiada znanej pozycji.
            if not roles:
                return []

            available_roles[champion] = roles

        # Najpierw analizujemy bohaterów posiadających
        # najmniej możliwych pozycji.
        #
        # Dzięki temu szybciej wykrywamy konflikty.
        ordered_champions = sorted(
            champions,
            key=lambda champion: (
                len(available_roles[champion]),
                champion
            )
        )

        assignments = []

        def backtrack(index, current_assignment):
            """
            Rekurencyjnie przypisuje kolejnych bohaterów
            do dostępnych pozycji.
            """

            # Warunek zakończenia rekurencji.
            # Wszyscy bohaterowie zostali przypisani.
            if index == len(ordered_champions):

                assignments.append(
                    current_assignment.copy()
                )

                return

            champion = ordered_champions[index]

            for position in available_roles[champion]:

                # Pozycja jest już zajęta.
                if position in current_assignment:
                    continue

                # Tymczasowe przypisanie bohatera.
                current_assignment[position] = champion

                # Przejście do kolejnego bohatera.
                backtrack(
                    index + 1,
                    current_assignment
                )

                # Cofnięcie decyzji, aby sprawdzić
                # pozostałe możliwe ustawienia.
                del current_assignment[position]

        # Rozpoczynamy od pustego przypisania.
        backtrack(0, {})

        return assignments

    # ==================================================
    # POPRAWNOŚĆ KOMPOZYCJI
    # ==================================================

    def is_composition_valid(
        self,
        champions,
        locked_roles=None
    ):
        """
        Kompozycja jest poprawna, jeżeli istnieje
        przynajmniej jedno przypisanie wszystkich
        bohaterów do różnych pozycji.
        """

        assignments = self.get_possible_assignments(
            champions,
            locked_roles
        )

        return len(assignments) > 0

    def is_composition_complete(
        self,
        champions,
        locked_roles=None
    ):
        """
        Kompozycja jest kompletna, jeżeli zawiera
        pięciu bohaterów i jest poprawna.
        """

        champions = list(champions)

        return (
            len(champions) == len(self.positions)
            and self.is_composition_valid(
                champions,
                locked_roles
            )
        )

    # ==================================================
    # ANALIZA ZAJĘTYCH I WOLNYCH POZYCJI
    # ==================================================

    def analyze_roles(
        self,
        champions,
        locked_roles=None
    ):
        """
        Analizuje status każdej pozycji na podstawie
        wszystkich możliwych przypisań.

        Statusy:

        occupied:
            Pozycja jest zajęta we wszystkich ustawieniach.

        open:
            Pozycja jest wolna we wszystkich ustawieniach.

        flexible:
            Pozycja może być zajęta lub wolna,
            zależnie od ustawienia bohaterów.

        unknown:
            Nie udało się znaleźć poprawnego ustawienia.
        """

        assignments = self.get_possible_assignments(
            champions,
            locked_roles
        )

        roles = {}

        if not assignments:

            for position in self.positions:

                roles[position] = {
                    "status": "unknown",
                    "possible_champions": [],
                    "can_be_empty": None
                }

            return {
                "valid": False,
                "assignment_count": 0,
                "roles": roles,
                "assignments": []
            }

        for position in self.positions:

            # Bohaterowie mogący zajmować tę pozycję
            # w dowolnym poprawnym ustawieniu.
            possible_champions = {
                assignment[position]
                for assignment in assignments
                if position in assignment
            }

            # Sprawdzamy, czy istnieje ustawienie,
            # w którym dana pozycja pozostaje wolna.
            can_be_empty = any(
                position not in assignment
                for assignment in assignments
            )

            if not possible_champions:

                status = "open"

            elif not can_be_empty:

                status = "occupied"

            else:

                status = "flexible"

            roles[position] = {
                "status": status,
                "possible_champions": sorted(
                    possible_champions
                ),
                "can_be_empty": can_be_empty
            }

        return {
            "valid": True,
            "assignment_count": len(assignments),
            "roles": roles,
            "assignments": assignments
        }

    def get_occupied_roles(
        self,
        champions,
        locked_roles=None
    ):
        """
        Zwraca pozycje zajęte we wszystkich
        poprawnych ustawieniach.
        """

        analysis = self.analyze_roles(
            champions,
            locked_roles
        )

        return [
            position
            for position, information
            in analysis["roles"].items()
            if information["status"] == "occupied"
        ]

    def get_available_roles(
        self,
        champions,
        locked_roles=None
    ):
        """
        Zwraca pozycje, które mogą pozostawać wolne.

        Uwzględnia pozycje open oraz flexible.
        """

        analysis = self.analyze_roles(
            champions,
            locked_roles
        )

        return [
            position
            for position, information
            in analysis["roles"].items()
            if information["status"] in (
                "open",
                "flexible"
            )
        ]

    # ==================================================
    # ANALIZA POTENCJALNYCH PICKÓW
    # ==================================================

    def can_add_champion(
        self,
        champions,
        candidate,
        locked_roles=None
    ):
        """
        Sprawdza, czy dodanie nowego bohatera pozwoli
        zachować poprawną kompozycję.
        """

        champions = list(champions)

        if candidate in champions:
            return False

        return self.is_composition_valid(
            champions + [candidate],
            locked_roles
        )

    def get_candidate_roles(
        self,
        champions,
        candidate,
        locked_roles=None
    ):
        """
        Zwraca pozycje, które kandydat może obsadzić
        w aktualnej kompozycji.

        Uwzględnia możliwość przesunięcia innych
        flex picków na alternatywne pozycje.
        """

        champions = list(champions)

        if candidate in champions:
            return []

        assignments = self.get_possible_assignments(
            champions + [candidate],
            locked_roles
        )

        candidate_roles = set()

        for assignment in assignments:

            for position, champion in assignment.items():

                if champion == candidate:

                    candidate_roles.add(position)

        return [
            position
            for position in self.positions
            if position in candidate_roles
        ]

    def filter_compatible_champions(
        self,
        champions,
        candidates,
        locked_roles=None
    ):
        """
        Filtruje kandydatów, pozostawiając wyłącznie
        bohaterów pasujących do kompozycji.
        """

        champions = list(champions)

        return sorted({
            candidate
            for candidate in candidates
            if self.can_add_champion(
                champions,
                candidate,
                locked_roles
            )
        })

    def get_compatible_picks(
        self,
        draft,
        side,
        locked_roles=None
    ):
        """
        Zwraca dostępnych bohaterów pasujących
        do kompozycji analizowanej drużyny.
        """

        self.validate_side(side)

        picks = draft.get_team_picks(side)

        candidates = draft.get_available_champions()

        return self.filter_compatible_champions(
            picks,
            candidates,
            locked_roles
        )

    # ==================================================
    # ANALIZA POTENCJALNYCH BANÓW
    # ==================================================

    def get_compatible_bans(
        self,
        draft,
        side,
        planned_champions=None,
        opponent_locked_roles=None
    ):
        """
        Zwraca potencjalnych kandydatów do zbanowania.

        Wyklucza:
        - bohaterów już wybranych lub zbanowanych,
        - bohaterów z naszej planowanej kompozycji,
        - bohaterów niepasujących do wolnych pozycji
          przeciwnika.

        Metoda nie ocenia jeszcze strategicznej
        wartości bana. Zrobi to BanEngine.
        """

        self.validate_side(side)

        if planned_champions is None:
            planned_champions = []

        protected = set(planned_champions)

        opponent_side = self.get_opponent_side(side)

        opponent_picks = draft.get_team_picks(
            opponent_side
        )

        candidates = [
            champion
            for champion in draft.get_available_champions()
            if champion not in protected
        ]

        return self.filter_compatible_champions(
            opponent_picks,
            candidates,
            opponent_locked_roles
        )

    # ==================================================
    # INTEGRACJA Z DRAFT INTENT PREDICTOR
    # ==================================================

    def get_allowed_by_position(
        self,
        draft,
        side,
        locked_roles=None
    ):
        """
        Przygotowuje słownik dozwolonych bohaterów
        dla poszczególnych pozycji.

        Wynik można przekazać bezpośrednio
        do ModelManager.predict_team_intent().

        Przykład:
        {
            "top": ["Gnar", "Rumble"],
            "jng": ["Vi", "Wukong"],
            "mid": ["Ahri", "Orianna"]
        }
        """

        self.validate_side(side)

        picks = draft.get_team_picks(side)

        available_roles = self.get_available_roles(
            picks,
            locked_roles
        )

        allowed = {
            position: []
            for position in available_roles
        }

        for candidate in draft.get_available_champions():

            candidate_roles = self.get_candidate_roles(
                picks,
                candidate,
                locked_roles
            )

            for position in candidate_roles:

                if position in allowed:

                    allowed[position].append(candidate)

        return {
            position: sorted(champions)
            for position, champions in allowed.items()
        }