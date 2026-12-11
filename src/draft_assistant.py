from src.model_manager import ModelManager
from src.draft_plan import DraftPlan
from src.pick_engine import PickEngine
from src.ban_engine import BanEngine
from src.composition_evaluator import CompositionEvaluator


class DraftAssistant:
    """
    Główna klasa aplikacji LoL Draft Assistant.

    Stanowi wspólny interfejs dla:
    - zarządzania przebiegiem draftu,
    - planowania własnej kompozycji,
    - przewidywania picków przeciwnika,
    - rekomendowania picków i banów,
    - oceny kompozycji,
    - porównywania alternatywnych wyborów.

    Interfejs użytkownika powinien komunikować się
    przede wszystkim z tą klasą.
    """

    def __init__(
        self,
        manager=None,
        own_side="blue",
        blue_first_pick=True
    ):
        """
        Inicjalizuje wszystkie moduły aplikacji.

        Opcjonalne przekazanie ModelManagera pozwala
        wykorzystać wcześniej wczytane modele.
        Jest to przydatne podczas testowania
        oraz korzystania ze Streamlit.
        """

        self.manager = (
            manager
            if manager is not None
            else ModelManager()
        )

        self.role_engine = self.manager.role_engine

        self.role_engine.validate_side(own_side)

        self.own_side = own_side

        # Tworzymy nowy stan draftu.
        self.draft = self.manager.create_draft(
            blue_first_pick=blue_first_pick
        )

        # Plan naszej drużyny.
        self.plan = DraftPlan(
            role_engine=self.role_engine,
            side=self.own_side
        )

        # Inicjalizacja silników rekomendacji.
        self.pick_engine = PickEngine(
            self.manager
        )

        self.ban_engine = BanEngine(
            self.manager
        )

        self.composition_evaluator = (
            CompositionEvaluator(
                self.manager
            )
        )

        # Znane pozycje bohaterów przeciwnika.
        #
        # Format:
        # {
        #     "Jinx": "bot",
        #     "Nautilus": "sup"
        # }
        #
        # Użytkownik może ręcznie określić pozycję,
        # jeżeli jest jej pewny.
        self.opponent_locked_roles = {}

    # ==================================================
    # INFORMACJE O DRUŻYNACH
    # ==================================================

    def get_own_side(self):
        """Zwraca stronę naszej drużyny."""

        return self.own_side

    def get_opponent_side(self):
        """Zwraca stronę przeciwnika."""

        return self.role_engine.get_opponent_side(
            self.own_side
        )

    def get_champions(self):
        """Zwraca listę wszystkich bohaterów."""

        return sorted(
            self.manager.champions
        )

    def get_available_champions(self):
        """Zwraca bohaterów dostępnych w drafcie."""

        return self.draft.get_available_champions()

    def get_unavailable_champions(self):
        """Zwraca bohaterów wybranych lub zbanowanych."""

        return self.draft.get_unavailable_champions()

    # ==================================================
    # ZARZĄDZANIE DRAFTEM
    # ==================================================

    def get_next_action(self):
        """
        Zwraca informacje o następnym ruchu.

        Przykład:
        {
            "step": 1,
            "action": "ban",
            "side": "blue",
            "number": 1,
            "column": "blue_ban1"
        }
        """

        return self.draft.get_next_action()

    def is_own_turn(self):
        """Sprawdza, czy aktualnie jest nasz ruch."""

        action = self.get_next_action()

        if action is None:

            return False

        return action["side"] == self.own_side

    def is_finished(self):
        """Sprawdza, czy draft został zakończony."""

        return self.draft.is_finished()

    def apply_action(self, champion):
        """
        Wykonuje rzeczywisty pick lub ban.

        Użytkownik może wprowadzać ruchy zarówno
        własnej drużyny, jak i przeciwnika.
        """

        action = self.draft.apply_action(
            champion
        )

        return action

    def undo_action(self):
        """
        Cofa ostatni pick lub ban.

        Usuwa również przypisania pozycji przeciwnika,
        które przestały obowiązywać.
        """

        action = self.draft.undo()

        enemy_picks = set(
            self.draft.get_team_picks(
                self.get_opponent_side()
            )
        )

        # Po cofnięciu picku jego pozycja
        # nie powinna pozostawać zablokowana.
        self.opponent_locked_roles = {
            champion: position

            for champion, position
            in self.opponent_locked_roles.items()

            if champion in enemy_picks
        }

        return action

    def reset(
        self,
        own_side=None,
        blue_first_pick=None,
        keep_plan=False
    ):
        """
        Rozpoczyna nowy draft.

        keep_plan=True pozwala zachować dotychczasową
        planowaną kompozycję, jeśli nie zmieniamy strony.
        """

        if own_side is None:

            own_side = self.own_side

        self.role_engine.validate_side(
            own_side
        )

        side_changed = (
            own_side != self.own_side
        )

        self.own_side = own_side

        self.draft.reset(
            blue_first_pick=blue_first_pick
        )

        if not keep_plan or side_changed:

            self.plan = DraftPlan(
                role_engine=self.role_engine,
                side=self.own_side
            )

        self.opponent_locked_roles.clear()

    # ==================================================
    # ZARZĄDZANIE PLANEM
    # ==================================================

    def set_planned_champion(
        self,
        position,
        champion,
        locked=None
    ):
        """
        Ustawia preferowanego bohatera na pozycji.

        locked=True oznacza zablokowaną preferencję.
        """

        self.plan.set_champion(
            position=position,
            champion=champion,
            locked=locked
        )

    def remove_planned_champion(self, position):
        """Usuwa bohatera z planu."""

        self.plan.remove_champion(
            position
        )

    def lock_planned_position(self, position):
        """Blokuje preferowanego bohatera."""

        self.plan.lock_position(
            position
        )

    def unlock_planned_position(self, position):
        """Odblokowuje preferowanego bohatera."""

        self.plan.unlock_position(
            position
        )

    def clear_plan(self):
        """Czyści całą planowaną kompozycję."""

        self.plan.clear()

    def get_plan(self):
        """Zwraca kopię planowanej kompozycji."""

        return self.plan.get_plan()

    def analyze_plan(self):
        """Analizuje aktualny plan oraz jego dostępność."""

        return self.plan.analyze(
            self.draft
        )

    def is_plan_compatible(self):
        """
        Sprawdza zgodność planowanej kompozycji
        z rzeczywistym stanem draftu.
        """

        return self.plan.is_compatible_with_draft(
            self.draft
        )

    # ==================================================
    # POZYCJE PRZECIWNIKA
    # ==================================================

    def lock_opponent_role(self, champion, position):
        """
        Ręcznie przypisuje pozycję przeciwnika.

        Możemy przypisać pozycję wyłącznie bohaterowi,
        który został już wybrany przez przeciwnika.
        """

        self.role_engine.validate_position(
            position
        )

        enemy_picks = self.draft.get_team_picks(
            self.get_opponent_side()
        )

        if champion not in enemy_picks:

            raise ValueError(
                "Bohater nie został wybrany "
                "przez przeciwnika"
            )

        candidate_roles = self.opponent_locked_roles.copy()

        candidate_roles[champion] = position

        # Sprawdzamy, czy nowe przypisanie
        # nadal umożliwia poprawną kompozycję.
        valid = self.role_engine.is_composition_valid(
            enemy_picks,
            locked_roles=candidate_roles
        )

        if not valid:

            raise ValueError(
                "Przypisanie powoduje konflikt pozycji"
            )

        self.opponent_locked_roles = candidate_roles

    def unlock_opponent_role(self, champion):
        """Usuwa ręcznie określoną pozycję przeciwnika."""

        self.opponent_locked_roles.pop(
            champion,
            None
        )

    def get_opponent_locked_roles(self):
        """Zwraca kopię ręcznie przypisanych pozycji."""

        return self.opponent_locked_roles.copy()

    def analyze_opponent_roles(self):
        """Analizuje aktualne pozycje przeciwnika."""

        return self.manager.analyze_opponent_roles(
            draft=self.draft,
            own_side=self.own_side,
            locked_roles=self.opponent_locked_roles
        )

    def analyze_own_roles(self):
        """Analizuje aktualne pozycje naszej drużyny."""

        return self.manager.analyze_team_roles(
            draft=self.draft,
            side=self.own_side,
            locked_roles=self.plan.get_picked_locked_roles(
                self.draft
            )
        )

    # ==================================================
    # PRZEWIDYWANIE INTENCJI PRZECIWNIKA
    # ==================================================

    def predict_opponent(self, top_k=5):
        """
        Przewiduje przyszłe picki przeciwnika
        dla jego potencjalnie wolnych pozycji.
        """

        return (
            self.manager
            .predict_role_aware_opponent_intent(
                draft=self.draft,
                own_side=self.own_side,
                top_k=top_k,
                opponent_locked_roles=(
                    self.opponent_locked_roles
                )
            )
        )

    def predict_opponent_next_pick(self, top_k=10):
        """
        Przewiduje kolejny pick przeciwnika.

        Metoda działa wyłącznie wtedy, gdy kolejny
        ruch rzeczywiście jest pickiem przeciwnika.
        """

        action = self.get_next_action()

        if action is None:

            return []

        if action["side"] != self.get_opponent_side():

            return []

        if action["action"] != "pick":

            return []

        return self.manager.predict_pick(
            self.draft,
            top_k=top_k
        )

    # ==================================================
    # REKOMENDACJE PICKÓW
    # ==================================================

    def recommend_picks(
        self,
        position=None,
        top_k=10
    ):
        """
        Rekomenduje picki dla naszej drużyny.

        Opcjonalnie użytkownik może wskazać pozycję,
        dla której poszukuje bohatera.
        """

        if not self.is_own_turn():

            return []

        action = self.get_next_action()

        if action["action"] != "pick":

            return []

        return self.pick_engine.recommend(
            draft=self.draft,
            side=self.own_side,
            plan=self.plan,
            position=position,
            top_k=top_k
        )

    # ==================================================
    # REKOMENDACJE BANÓW
    # ==================================================

    def recommend_bans(self, top_k=10):
        """
        Rekomenduje strategiczne bany.

        Uwzględnia:
        - naszą planowaną kompozycję,
        - aktualne picki obu drużyn,
        - przewidywane picki przeciwnika,
        - wolne pozycje przeciwnika,
        - historyczne statystyki.
        """

        if not self.is_own_turn():

            return []

        action = self.get_next_action()

        if action["action"] != "ban":

            return []

        return self.ban_engine.recommend(
            draft=self.draft,
            side=self.own_side,
            plan=self.plan,
            top_k=top_k,
            opponent_locked_roles=(
                self.opponent_locked_roles
            )
        )

    def evaluate_ban(self, champion):
        """
        Analizuje konkretną postać, którą użytkownik
        rozważa zbanować.
        """

        return self.ban_engine.evaluate_ban(
            draft=self.draft,
            side=self.own_side,
            champion=champion,
            plan=self.plan,
            opponent_locked_roles=(
                self.opponent_locked_roles
            )
        )

    # ==================================================
    # AUTOMATYCZNY WYBÓR REKOMENDACJI
    # ==================================================

    def recommend_next_action(
        self,
        top_k=10,
        position=None
    ):
        """
        Automatycznie wybiera odpowiedni silnik
        na podstawie aktualnego etapu draftu.

        Podczas ruchu przeciwnika nie rekomenduje
        mu strategicznych picków ani banów.

        Zamiast tego wykorzystujemy osobne metody
        przewidywania jego przyszłych picków.
        """

        if not self.is_own_turn():

            return []

        action = self.get_next_action()

        if action["action"] == "ban":

            return self.recommend_bans(
                top_k=top_k
            )

        return self.recommend_picks(
            position=position,
            top_k=top_k
        )

    # ==================================================
    # OCENA SZANS ZWYCIĘSTWA
    # ==================================================

    def predict_win(self):
        """
        Zwraca eksperymentalną estymację zwycięstwa
        obu drużyn na podstawie aktualnego draftu.
        """

        probabilities = self.manager.predict_win(
            self.draft
        )

        return {
            "blue": probabilities["blue"],

            "red": probabilities["red"],

            "own": probabilities[self.own_side],

            "opponent": probabilities[
                self.get_opponent_side()
            ]
        }

    def evaluate_current_composition(self):
        """Analizuje aktualne kompozycje obu drużyn."""

        own_roles = self.plan.get_picked_locked_roles(
            self.draft
        )

        if self.own_side == "blue":

            blue_roles = own_roles

            red_roles = self.opponent_locked_roles

        else:

            blue_roles = self.opponent_locked_roles

            red_roles = own_roles

        return self.composition_evaluator.evaluate_composition(
            draft=self.draft,

            blue_picks=self.draft.get_team_picks("blue"),

            red_picks=self.draft.get_team_picks("red"),

            blue_locked_roles=blue_roles,

            red_locked_roles=red_roles
        )

    def evaluate_planned_composition(
        self,
        scenario_count=5
    ):
        """
        Ocenia planowaną kompozycję przeciwko
        potencjalnym kompozycjom przeciwnika.
        """

        return self.composition_evaluator.evaluate_plan(
            draft=self.draft,
            plan=self.plan,
            scenario_count=scenario_count,
            opponent_locked_roles=(
                self.opponent_locked_roles
            )
        )

    # ==================================================
    # PORÓWNYWANIE ALTERNATYWNEGO PICKU
    # ==================================================

    def compare_planned_pick(
        self,
        position,
        alternative_champion,
        scenario_count=5
    ):
        """
        Porównuje aktualny plan z alternatywnym pickiem.

        Obie kompozycje są porównywane względem tych
        samych scenariuszy przeciwnika.

        Oryginalny plan nigdy nie jest modyfikowany.
        """

        self.role_engine.validate_position(
            position
        )

        original_champion = self.plan.get_champion(
            position
        )

        if original_champion is None:

            raise ValueError(
                "Najpierw zaplanuj bohatera "
                "na tej pozycji"
            )

        # Tworzymy kopię planu.
        alternative_plan = self.plan.clone()

        alternative_plan.set_champion(
            position=position,
            champion=alternative_champion
        )

        evaluator = self.composition_evaluator

        original_composition = (
            evaluator.get_plan_composition(
                self.draft,
                self.plan
            )
        )

        alternative_composition = (
            evaluator.get_plan_composition(
                self.draft,
                alternative_plan
            )
        )

        # Rezerwujemy bohaterów z obu kompozycji.
        # Dzięki temu potencjalny przeciwnik nie może
        # wykorzystać żadnego z porównywanych picków.
        reserved_champions = (
            set(original_composition)
            | set(alternative_composition)
        )

        scenarios = evaluator.generate_opponent_scenarios(
            draft=self.draft,
            own_side=self.own_side,
            reserved_champions=reserved_champions,
            scenario_count=scenario_count,
            beam_width=max(30, scenario_count),
            opponent_locked_roles=(
                self.opponent_locked_roles
            )
        )

        comparisons = []

        for scenario in scenarios:

            comparison = evaluator.compare_compositions(
                draft=self.draft,
                side=self.own_side,
                composition_a=original_composition,
                composition_b=alternative_composition,
                opponent_picks=scenario["picks"]
            )

            comparisons.append(comparison)

        count = len(comparisons)

        if count > 0:

            average_original = sum(
                item["win_probability_a"]
                for item in comparisons
            ) / count

            average_alternative = sum(
                item["win_probability_b"]
                for item in comparisons
            ) / count

            difference_pp = (
                average_alternative
                - average_original
            ) * 100

        else:

            average_original = None

            average_alternative = None

            difference_pp = None

        return {
            "position": position,

            "original_champion": original_champion,

            "alternative_champion": alternative_champion,

            "original_composition": original_composition,

            "alternative_composition": alternative_composition,

            "average_original_probability": average_original,

            "average_alternative_probability": (
                average_alternative
            ),

            "win_difference_pp": difference_pp,

            "scenario_count": count,

            "comparisons": comparisons,

            "model_warning": (
                "Różnica dotyczy estymacji modelu, "
                "a nie potwierdzonego wpływu picku "
                "na zwycięstwo."
            )
        }

    # ==================================================
    # INFORMACJE DLA INTERFEJSU UŻYTKOWNIKA
    # ==================================================

    def get_state(self):
        """
        Zwraca aktualny stan aplikacji w jednym słowniku.

        Interfejs Streamlit wykorzysta tę metodę
        do wyświetlania przebiegu draftu.
        """

        return {
            "own_side": self.own_side,

            "opponent_side": self.get_opponent_side(),

            "blue_first_pick": self.draft.blue_first_pick,

            "current_step": self.draft.current_step,

            "finished": self.is_finished(),

            "own_turn": self.is_own_turn(),

            "next_action": self.get_next_action(),

            "blue": {
                "picks": self.draft.get_team_picks(
                    "blue"
                ),

                "bans": self.draft.get_team_bans(
                    "blue"
                )
            },

            "red": {
                "picks": self.draft.get_team_picks(
                    "red"
                ),

                "bans": self.draft.get_team_bans(
                    "red"
                )
            },

            "plan": self.get_plan(),

            "plan_compatible": self.is_plan_compatible(),

            "opponent_locked_roles": (
                self.get_opponent_locked_roles()
            ),

            "available_champions": (
                self.get_available_champions()
            ),

            "history": [
                event.copy()
                for event in self.draft.history
            ]
        }

    def get_model_info(self):
        """Zwraca informacje o wytrenowanych modelach."""

        return self.manager.get_model_info()