from itertools import combinations, product
from math import log

import numpy as np

from src.draft_state import EMPTY, POSITIONS


class CompositionEvaluator:
    """
    Moduł odpowiedzialny za analizowanie i porównywanie
    kompozycji drużyn.

    Wykorzystuje:
    - Win Predictor,
    - Draft Intent Predictor,
    - Champion Statistics,
    - Role Engine,
    - Draft Plan.

    Nie modyfikuje rzeczywistego stanu draftu.
    """

    def __init__(self, manager, min_samples=20):

        self.manager = manager

        self.statistics = manager.champion_statistics

        self.role_engine = manager.role_engine

        # Minimalna liczba historycznych obserwacji
        # wymagana do wyróżnienia synergii lub countera.
        self.min_samples = min_samples

    # ==================================================
    # WALIDACJA
    # ==================================================

    def validate_composition(self, champions):
        """Sprawdza podstawową poprawność kompozycji."""

        if len(champions) > 5:

            raise ValueError(
                "Kompozycja nie może zawierać "
                "więcej niż 5 bohaterów"
            )

        if len(champions) != len(set(champions)):

            raise ValueError(
                "Kompozycja zawiera powtórzonych bohaterów"
            )

        unknown = set(champions) - set(
            self.manager.champions
        )

        if unknown:

            raise ValueError(
                f"Nieznani bohaterowie: {sorted(unknown)}"
            )

    def validate_compositions(
        self,
        draft,
        blue_picks,
        red_picks
    ):
        """
        Sprawdza poprawność obu kompozycji.

        Hipotetyczna kompozycja musi zachowywać
        dotychczasowe rzeczywiste picki i bany.
        """

        self.validate_composition(blue_picks)

        self.validate_composition(red_picks)

        duplicated = set(blue_picks) & set(red_picks)

        if duplicated:

            raise ValueError(
                "Bohaterowie występują w obu drużynach: "
                f"{sorted(duplicated)}"
            )

        banned = set(
            draft.get_team_bans("blue")
            + draft.get_team_bans("red")
        )

        selected = set(blue_picks) | set(red_picks)

        conflicts = selected & banned

        if conflicts:

            raise ValueError(
                "Kompozycja zawiera zbanowanych bohaterów: "
                f"{sorted(conflicts)}"
            )

        for side, picks in [
            ("blue", blue_picks),
            ("red", red_picks)
        ]:

            actual_picks = set(
                draft.get_team_picks(side)
            )

            if not actual_picks.issubset(set(picks)):

                raise ValueError(
                    f"Kompozycja {side} nie zachowuje "
                    "rzeczywistych picków"
                )

    # ==================================================
    # HIPOTETYCZNY STAN DRAFTU
    # ==================================================

    def create_hypothetical_draft(
        self,
        draft,
        blue_picks,
        red_picks
    ):
        """
        Tworzy kopię stanu draftu zawierającą
        hipotetyczne kompozycje.

        Zachowuje rzeczywiste bany oraz informację
        o drużynie posiadającej pierwszy pick.

        Nie tworzy fikcyjnych banów.

        UWAGA:
        Taki obiekt służy wyłącznie do analizy.
        Nie należy wykonywać na nim apply_action()
        ani używać go jako rzeczywistego draftu.
        """

        blue_picks = list(blue_picks)

        red_picks = list(red_picks)

        self.validate_compositions(
            draft,
            blue_picks,
            red_picks
        )

        simulated = draft.clone()

        for side, picks in [
            ("blue", blue_picks),
            ("red", red_picks)
        ]:

            # Zachowujemy kolejność rzeczywistych picków.
            actual = draft.get_team_picks(side)

            additional = [
                champion
                for champion in picks
                if champion not in actual
            ]

            ordered_picks = actual + additional

            # Ustawiamy wyłącznie kolumny picków.
            for number in range(1, 6):

                column = f"{side}_pick{number}"

                if number <= len(ordered_picks):

                    simulated.state[column] = (
                        ordered_picks[number - 1]
                    )

                else:

                    simulated.state[column] = EMPTY

        # Liczba wszystkich znanych decyzji.
        # Nie musi odpowiadać rzeczywistemu etapowi
        # klasycznej kolejności draftu.
        simulated.current_step = sum(
            value != EMPTY
            for value in simulated.state.values()
        )

        return simulated

    # ==================================================
    # STATYSTYKI BOHATERÓW
    # ==================================================

    def analyze_champions(self, champions):
        """Zwraca historyczne statystyki bohaterów."""

        records = []

        for champion in champions:

            statistic = self.statistics.get_champion(
                champion
            )

            records.append({
                "champion": champion,
                **statistic
            })

        records.sort(
            key=lambda item: (
                -item["win_rate"],
                item["champion"]
            )
        )

        average_wr, average_samples = (
            self.statistics.average_statistics(records)
        )

        return {
            "average_win_rate": average_wr,

            "average_samples": average_samples,

            "champions": records
        }

    # ==================================================
    # ANALIZA SYNERGII
    # ==================================================

    def analyze_synergies(self, champions, top_k=3):
        """
        Analizuje wszystkie pary bohaterów
        należących do jednej drużyny.

        Dla pięciu bohaterów otrzymamy 10 par.
        """

        records = []

        for champion_a, champion_b in combinations(
            sorted(champions),
            2
        ):

            statistic = self.statistics.get_synergy(
                champion_a,
                champion_b
            )

            records.append({
                "champion_1": champion_a,
                "champion_2": champion_b,
                **statistic
            })

        average_wr, average_samples = (
            self.statistics.average_statistics(records)
        )

        # Odrzucamy pary o zbyt małej liczbie obserwacji
        # wyłącznie przy wyróżnianiu najlepszych
        # i najgorszych synergii.
        reliable = [
            record
            for record in records
            if record["games"] >= self.min_samples
        ]

        best = sorted(
            [
                record
                for record in reliable
                if record["win_rate"] > 0.5
            ],
            key=lambda item: -item["win_rate"]
        )[:top_k]

        worst = sorted(
            [
                record
                for record in reliable
                if record["win_rate"] < 0.5
            ],
            key=lambda item: item["win_rate"]
        )[:top_k]

        return {
            "average_win_rate": average_wr,

            "average_samples": average_samples,

            "pair_count": len(records),

            "reliable_pair_count": len(reliable),

            "best": best,

            "worst": worst,

            "all": records
        }

    # ==================================================
    # ANALIZA COUNTERÓW
    # ==================================================

    def analyze_counters(
        self,
        own_picks,
        enemy_picks,
        top_k=3
    ):
        """
        Analizuje zestawienia naszych bohaterów
        przeciwko bohaterom przeciwnika.

        Dla pełnych kompozycji otrzymamy 25 par.

        Counter oznacza tutaj historyczną skuteczność
        przeciwko drużynie zawierającej danego bohatera,
        a nie wyłącznie bezpośredni matchup na linii.
        """

        records = []

        for champion, opponent in product(
            own_picks,
            enemy_picks
        ):

            statistic = self.statistics.get_counter(
                champion,
                opponent
            )

            records.append({
                "champion": champion,

                "opponent": opponent,

                **statistic
            })

        average_wr, average_samples = (
            self.statistics.average_statistics(records)
        )

        reliable = [
            record
            for record in records
            if record["games"] >= self.min_samples
        ]

        advantages = sorted(
            [
                record
                for record in reliable
                if record["win_rate"] > 0.5
            ],
            key=lambda item: -item["win_rate"]
        )[:top_k]

        threats = sorted(
            [
                record
                for record in reliable
                if record["win_rate"] < 0.5
            ],
            key=lambda item: item["win_rate"]
        )[:top_k]

        return {
            "average_win_rate": average_wr,

            "average_samples": average_samples,

            "pair_count": len(records),

            "reliable_pair_count": len(reliable),

            "advantages": advantages,

            "threats": threats,

            "all": records
        }

    # ==================================================
    # ANALIZA DRUŻYNY
    # ==================================================

    def analyze_team(
        self,
        own_picks,
        enemy_picks,
        locked_roles=None
    ):
        """
        Łączy wszystkie statystyki jednej drużyny.
        """

        return {
            "picks": list(own_picks),

            "pick_count": len(own_picks),

            "complete": len(own_picks) == 5,

            "roles": self.role_engine.analyze_roles(
                own_picks,
                locked_roles=locked_roles
            ),

            "champions": self.analyze_champions(
                own_picks
            ),

            "synergies": self.analyze_synergies(
                own_picks
            ),

            "counters": self.analyze_counters(
                own_picks,
                enemy_picks
            )
        }

    # ==================================================
    # OCENA KOMPOZYCJI
    # ==================================================

    def evaluate_composition(
        self,
        draft,
        blue_picks,
        red_picks,
        blue_locked_roles=None,
        red_locked_roles=None
    ):
        """
        Ocenia dowolną kompozycję obu drużyn,
        zachowując znane rzeczywiste decyzje.
        """

        blue_picks = list(blue_picks)

        red_picks = list(red_picks)

        simulated = self.create_hypothetical_draft(
            draft,
            blue_picks,
            red_picks
        )

        probabilities = self.manager.predict_win(
            simulated
        )

        blue_analysis = self.analyze_team(
            blue_picks,
            red_picks,
            locked_roles=blue_locked_roles
        )

        red_analysis = self.analyze_team(
            red_picks,
            blue_picks,
            locked_roles=red_locked_roles
        )

        hypothetical = (
            set(blue_picks)
            != set(draft.get_team_picks("blue"))

            or

            set(red_picks)
            != set(draft.get_team_picks("red"))
        )

        return {
            "blue_win_probability": probabilities["blue"],

            "red_win_probability": probabilities["red"],

            "blue": blue_analysis,

            "red": red_analysis,

            "hypothetical": hypothetical,

            "roles_valid": (
                blue_analysis["roles"]["valid"]
                and red_analysis["roles"]["valid"]
            ),

            "both_complete": (
                len(blue_picks) == 5
                and len(red_picks) == 5
            ),

            "model_warning": (
                "Wynik Win Predictora jest "
                "eksperymentalną estymacją o ograniczonej "
                "wiarygodności."
            )
        }

    def evaluate_current(self, draft):
        """
        Ocenia aktualny stan rzeczywistego draftu.
        """

        return self.evaluate_composition(
            draft=draft,

            blue_picks=draft.get_team_picks("blue"),

            red_picks=draft.get_team_picks("red")
        )

    # ==================================================
    # PLANOWANA KOMPOZYCJA
    # ==================================================

    def get_plan_composition(self, draft, plan):
        """
        Łączy aktualne picki użytkownika
        z jego planowanymi bohaterami.

        Bohaterowie już wybrani nie są dodawani ponownie.
        """

        if not plan.is_compatible_with_draft(draft):

            raise ValueError(
                "Plan jest niezgodny z aktualnym draftem"
            )

        own_picks = draft.get_team_picks(plan.side)

        planned_picks = plan.get_planned_champions()

        return list(
            dict.fromkeys(own_picks + planned_picks)
        )

    def get_plan_roles(self, plan):
        """
        Zamienia plan na słownik wymagany
        przez RoleEngine.

        DraftPlan przechowuje:
            pozycja -> bohater

        RoleEngine oczekuje:
            bohater -> pozycja

        Przy ocenie konkretnej planowanej kompozycji
        respektujemy wszystkie określone pozycje,
        również preferencje nieoznaczone jako locked.
        """

        return {
            champion: position

            for position, champion in plan.get_plan().items()

            if champion is not None
        }

    # ==================================================
    # SCENARIUSZE PRZECIWNIKA
    # ==================================================

    def generate_opponent_scenarios(
        self,
        draft,
        own_side,
        reserved_champions=None,
        scenario_count=5,
        beam_width=30,
        opponent_locked_roles=None
    ):
        """
        Generuje możliwe kompozycje przeciwnika.

        Wykorzystujemy przybliżony Beam Search:
        na każdym etapie zachowujemy tylko określoną
        liczbę najlepiej ocenianych częściowych
        kompozycji.

        Nie symulujemy kolejności przyszłych banów.

        Wynik scenariusza jest heurystyczną oceną
        opartą na predykcjach pozycyjnych, a nie
        rzeczywistym prawdopodobieństwem wystąpienia
        pełnej kompozycji.
        """

        self.role_engine.validate_side(own_side)

        if scenario_count < 1:

            raise ValueError(
                "scenario_count musi być większe od zera"
            )

        if beam_width < scenario_count:

            raise ValueError(
                "beam_width nie może być mniejsze "
                "od scenario_count"
            )

        reserved = set(reserved_champions or [])

        enemy_side = self.role_engine.get_opponent_side(
            own_side
        )

        enemy_picks = draft.get_team_picks(enemy_side)

        assignments = (
            self.role_engine.get_possible_assignments(
                enemy_picks,
                locked_roles=opponent_locked_roles
            )
        )

        if not assignments:

            return []

        if reserved & set(enemy_picks):

            raise ValueError(
                "Zarezerwowani bohaterowie zostali już "
                "wybrani przez przeciwnika"
            )

        # Jeśli przeciwnik posiada pełną kompozycję,
        # nie musimy przewidywać kolejnych picków.
        if len(enemy_picks) == 5:

            return [{
                "picks": list(enemy_picks),

                "roles": assignments[0],

                "scenario_score": 1.0,

                "predicted_count": 0
            }]

        result = (
            self.manager.predict_role_aware_opponent_intent(
                draft=draft,

                own_side=own_side,

                top_k=len(self.manager.champions),

                opponent_locked_roles=opponent_locked_roles
            )
        )

        if not result["valid"]:

            return []

        predictions = result["predictions"]

        unavailable = draft.get_unavailable_champions()

        unavailable = unavailable | reserved

        candidates_by_position = {}

        for position in POSITIONS:

            candidates_by_position[position] = [
                prediction

                for prediction in predictions.get(
                    position,
                    []
                )

                if prediction["champion"] not in unavailable

                and prediction["probability"] > 0
            ]

        # Każde możliwe przypisanie flex picków
        # staje się punktem początkowym wyszukiwania.
        beam = [
            {
                "roles": assignment.copy(),
                "log_score": 0.0
            }
            for assignment in assignments
        ]

        missing_count = 5 - len(enemy_picks)

        for _ in range(missing_count):

            expanded = []

            for scenario in beam:

                roles = scenario["roles"]

                used = set(roles.values())

                missing_positions = [
                    position

                    for position in POSITIONS

                    if position not in roles
                ]

                # Najpierw uzupełniamy pozycję,
                # dla której mamy najmniej kandydatów.
                # Ogranicza to ryzyko konfliktów.
                position = min(
                    missing_positions,

                    key=lambda pos: sum(
                        candidate["champion"] not in used

                        for candidate in
                        candidates_by_position[pos]
                    )
                )

                for candidate in candidates_by_position[
                    position
                ]:

                    champion = candidate["champion"]

                    if champion in used:

                        continue

                    new_roles = roles.copy()

                    new_roles[position] = champion

                    probability = float(
                        candidate["probability"]
                    )

                    # Logarytmy umożliwiają wygodne
                    # łączenie małych prawdopodobieństw.
                    new_log_score = (
                        scenario["log_score"]
                        + log(probability)
                    )

                    expanded.append({
                        "roles": new_roles,

                        "log_score": new_log_score
                    })

            if not expanded:

                return []

            # Usuwamy identyczne przypisania pozycji.
            unique = {}

            for scenario in expanded:

                key = tuple(
                    sorted(scenario["roles"].items())
                )

                previous = unique.get(key)

                if (
                    previous is None

                    or scenario["log_score"]
                    > previous["log_score"]
                ):

                    unique[key] = scenario

            beam = sorted(
                unique.values(),

                key=lambda item: -item["log_score"]

            )[:beam_width]

        scenarios = []

        seen_compositions = set()

        for scenario in beam:

            roles = scenario["roles"]

            picks = [
                roles[position]
                for position in POSITIONS
            ]

            # Kompozycje o tych samych bohaterach,
            # ale różnych przypisaniach flex picków,
            # traktujemy jako jeden scenariusz.
            key = tuple(sorted(picks))

            if key in seen_compositions:

                continue

            seen_compositions.add(key)

            # Średnia geometryczna sygnałów pozycyjnych.
            # Nie jest to wspólne prawdopodobieństwo
            # wystąpienia pięciu bohaterów.
            score = float(
                np.exp(
                    scenario["log_score"] / missing_count
                )
            )

            scenarios.append({
                "picks": picks,

                "roles": roles,

                "scenario_score": score,

                "predicted_count": missing_count
            })

            if len(scenarios) >= scenario_count:

                break

        return scenarios

    # ==================================================
    # OCENA PLANU W RÓŻNYCH SCENARIUSZACH
    # ==================================================

    def evaluate_plan(
        self,
        draft,
        plan,
        scenario_count=5,
        opponent_locked_roles=None
    ):
        """
        Ocenia planowaną kompozycję użytkownika
        przeciwko aktualnej oraz potencjalnym
        kompozycjom przeciwnika.
        """

        own_picks = self.get_plan_composition(
            draft,
            plan
        )

        own_roles = self.get_plan_roles(plan)

        enemy_side = self.role_engine.get_opponent_side(
            plan.side
        )

        enemy_picks = draft.get_team_picks(enemy_side)

        # Najpierw oceniamy plan względem tego,
        # co rzeczywiście wiemy o przeciwniku.
        if plan.side == "blue":

            current_evaluation = (
                self.evaluate_composition(
                    draft,

                    blue_picks=own_picks,

                    red_picks=enemy_picks,

                    blue_locked_roles=own_roles,

                    red_locked_roles=opponent_locked_roles
                )
            )

        else:

            current_evaluation = (
                self.evaluate_composition(
                    draft,

                    blue_picks=enemy_picks,

                    red_picks=own_picks,

                    blue_locked_roles=opponent_locked_roles,

                    red_locked_roles=own_roles
                )
            )

        scenarios = self.generate_opponent_scenarios(
            draft=draft,

            own_side=plan.side,

            reserved_champions=own_picks,

            scenario_count=scenario_count,

            beam_width=max(30, scenario_count),

            opponent_locked_roles=opponent_locked_roles
        )

        evaluations = []

        for scenario in scenarios:

            enemy_roles = {
                champion: position

                for position, champion
                in scenario["roles"].items()
            }

            if plan.side == "blue":

                evaluation = self.evaluate_composition(
                    draft,

                    blue_picks=own_picks,

                    red_picks=scenario["picks"],

                    blue_locked_roles=own_roles,

                    red_locked_roles=enemy_roles
                )

            else:

                evaluation = self.evaluate_composition(
                    draft,

                    blue_picks=scenario["picks"],

                    red_picks=own_picks,

                    blue_locked_roles=enemy_roles,

                    red_locked_roles=own_roles
                )

            own_probability = evaluation[
                f"{plan.side}_win_probability"
            ]

            evaluations.append({
                "opponent_picks": scenario["picks"],

                "opponent_roles": scenario["roles"],

                "scenario_score": scenario["scenario_score"],

                "win_probability": own_probability,

                "evaluation": evaluation
            })

        probabilities = [
            item["win_probability"]
            for item in evaluations
        ]

        if probabilities:

            summary = {
                "average_win_probability": float(
                    np.mean(probabilities)
                ),

                "minimum_win_probability": float(
                    np.min(probabilities)
                ),

                "maximum_win_probability": float(
                    np.max(probabilities)
                ),

                "scenario_count": len(probabilities)
            }

        else:

            summary = {
                "average_win_probability": None,

                "minimum_win_probability": None,

                "maximum_win_probability": None,

                "scenario_count": 0
            }

        return {
            "side": plan.side,

            "planned_picks": own_picks,

            "complete": len(own_picks) == 5,

            "current_evaluation": current_evaluation,

            "scenarios": evaluations,

            "summary": summary
        }

    # ==================================================
    # PORÓWNYWANIE KOMPOZYCJI
    # ==================================================

    def compare_compositions(
        self,
        draft,
        side,
        composition_a,
        composition_b,
        opponent_picks
    ):
        """
        Porównuje dwie kompozycje przeciwko temu
        samemu zestawowi bohaterów przeciwnika.

        Dzięki temu obie kompozycje są oceniane
        w porównywalnych warunkach.
        """

        self.role_engine.validate_side(side)

        composition_a = list(composition_a)

        composition_b = list(composition_b)

        opponent_picks = list(opponent_picks)

        if len(composition_a) != len(composition_b):

            raise ValueError(
                "Porównywane kompozycje muszą zawierać "
                "taką samą liczbę bohaterów"
            )

        if side == "blue":

            result_a = self.evaluate_composition(
                draft,
                composition_a,
                opponent_picks
            )

            result_b = self.evaluate_composition(
                draft,
                composition_b,
                opponent_picks
            )

        else:

            result_a = self.evaluate_composition(
                draft,
                opponent_picks,
                composition_a
            )

            result_b = self.evaluate_composition(
                draft,
                opponent_picks,
                composition_b
            )

        probability_a = result_a[
            f"{side}_win_probability"
        ]

        probability_b = result_b[
            f"{side}_win_probability"
        ]

        difference = probability_b - probability_a

        # Różnice statystyk historycznych.
        synergy_difference = (
            result_b[side]["synergies"]["average_win_rate"]

            - result_a[side]["synergies"]["average_win_rate"]
        )

        counter_difference = (
            result_b[side]["counters"]["average_win_rate"]

            - result_a[side]["counters"]["average_win_rate"]
        )

        champion_difference = (
            result_b[side]["champions"]["average_win_rate"]

            - result_a[side]["champions"]["average_win_rate"]
        )

        return {
            "side": side,

            "composition_a": result_a,

            "composition_b": result_b,

            "win_probability_a": probability_a,

            "win_probability_b": probability_b,

            "win_difference_pp": difference * 100,

            "synergy_difference_pp": synergy_difference * 100,

            "counter_difference_pp": counter_difference * 100,

            "champion_difference_pp": champion_difference * 100,

            "removed_champions": sorted(
                set(composition_a) - set(composition_b)
            ),

            "added_champions": sorted(
                set(composition_b) - set(composition_a)
            )
        }