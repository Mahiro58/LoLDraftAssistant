from src.draft_state import POSITIONS


class PickEngine:
    """
    Silnik rekomendacji strategicznych picków.

    Łączy historyczne statystyki, analizę pozycji,
    planowaną kompozycję oraz predykcje modeli ML.

    Ocena strategiczna nie jest prawdopodobieństwem
    zwycięstwa.
    """

    DEFAULT_WEIGHTS = {
        "champion": 0.15,
        "synergy": 0.25,
        "counter": 0.25,
        "plan": 0.20,
        "pick_prediction": 0.10,
        "win_prediction": 0.05
    }

    def __init__(self, model_manager, weights=None):

        self.manager = model_manager

        self.role_engine = model_manager.role_engine

        self.statistics = (
            model_manager.champion_statistics
        )

        self.weights = self.DEFAULT_WEIGHTS.copy()

        if weights is not None:

            self.set_weights(weights)

    # ==================================================
    # KONFIGURACJA I WALIDACJA
    # ==================================================

    def set_weights(self, weights):
        """
        Aktualizuje wagi składników oceny strategicznej.

        Wagi muszą być nieujemne i sumować się do 1.
        """

        updated_weights = self.weights.copy()

        for name, value in weights.items():

            if name not in updated_weights:
                raise ValueError(
                    f"Nieznany składnik oceny: {name}"
                )

            value = float(value)

            if not 0 <= value <= 1:
                raise ValueError(
                    "Waga musi należeć do zakresu 0-1"
                )

            updated_weights[name] = value

        if abs(sum(updated_weights.values()) - 1.0) > 1e-8:
            raise ValueError(
                "Suma wag musi wynosić 1"
            )

        self.weights = updated_weights

    def get_weights(self):
        """Zwraca aktualną konfigurację wag."""

        return self.weights.copy()

    @staticmethod
    def clamp(value):
        """Ogranicza wartość do zakresu 0-1."""

        return max(0.0, min(1.0, float(value)))

    def validate_request(
        self,
        draft,
        side,
        plan=None,
        position=None
    ):
        """Sprawdza poprawność żądania rekomendacji."""

        self.role_engine.validate_side(side)

        if position is not None:

            self.role_engine.validate_position(
                position
            )

        if plan is not None and plan.side != side:
            raise ValueError(
                "Plan należy do innej drużyny"
            )

        if draft.is_finished():
            raise ValueError(
                "Draft został zakończony"
            )

        next_action = draft.get_next_action()

        if next_action["action"] != "pick":
            raise ValueError(
                "Aktualny ruch nie jest pickiem"
            )

        if next_action["side"] != side:
            raise ValueError(
                "Aktualnie wybiera przeciwna drużyna"
            )

    # ==================================================
    # ANALIZA KANDYDATÓW
    # ==================================================

    def get_locked_roles(self, draft, plan=None):
        """
        Zwraca wymuszone pozycje bohaterów,
        którzy zostali już faktycznie wybrani.
        """

        if plan is None:
            return {}

        return plan.get_picked_locked_roles(
            draft
        )

    def get_candidates(
        self,
        draft,
        side,
        plan=None,
        position=None
    ):
        """
        Zwraca dostępnych kandydatów pasujących
        do aktualnej kompozycji.

        Opcjonalnie ogranicza wyniki do jednej pozycji.
        """

        self.validate_request(
            draft,
            side,
            plan,
            position
        )

        own_picks = draft.get_team_picks(side)

        locked_roles = self.get_locked_roles(
            draft,
            plan
        )

        candidates = []

        for champion in draft.get_available_champions():

            roles = self.role_engine.get_candidate_roles(
                own_picks,
                champion,
                locked_roles
            )

            if not roles:
                continue

            if position is not None:

                if position not in roles:
                    continue

                roles = [position]

            candidates.append({
                "champion": champion,
                "positions": roles
            })

        return candidates

    # ==================================================
    # HISTORYCZNA SKUTECZNOŚĆ BOHATERA
    # ==================================================

    def evaluate_champion(self, champion):
        """
        Pobiera wygładzoną historyczną skuteczność
        pojedynczego bohatera.
        """

        record = self.statistics.get_champion(
            champion
        )

        return {
            "score": float(record["win_rate"]),
            "games": record["games"],
            "wins": record["wins"]
        }

    # ==================================================
    # ANALIZA PLANOWANEJ KOMPOZYCJI
    # ==================================================

    def get_compatible_planned_allies(
        self,
        draft,
        side,
        champion,
        position,
        plan=None
    ):
        """
        Zwraca planowanych sojuszników, którzy mogą
        wspólnie wystąpić z ocenianym kandydatem.

        Nie dodaje ich do faktycznego stanu draftu.
        """

        if plan is None:
            return []

        own_picks = draft.get_team_picks(side)

        combined = own_picks + [champion]

        locked_roles = self.get_locked_roles(
            draft,
            plan
        )

        locked_roles[champion] = position

        # Najpierw uwzględniamy zablokowane preferencje.
        ordered_positions = sorted(
            POSITIONS,
            key=lambda role: (
                not plan.is_locked(role),
                POSITIONS.index(role)
            )
        )

        planned_allies = []

        for planned_position in ordered_positions:

            planned_champion = plan.get_champion(
                planned_position
            )

            if planned_champion is None:
                continue

            if planned_champion == champion:
                continue

            if planned_position == position:
                continue

            if plan.get_champion_status(
                draft,
                planned_position
            ) != "available":
                continue

            proposed_champions = (
                combined + [planned_champion]
            )

            proposed_roles = locked_roles.copy()

            proposed_roles[planned_champion] = (
                planned_position
            )

            if self.role_engine.is_composition_valid(
                proposed_champions,
                proposed_roles
            ):

                combined = proposed_champions

                locked_roles = proposed_roles

                planned_allies.append(
                    planned_champion
                )

        return planned_allies

    def evaluate_plan(
        self,
        draft,
        side,
        champion,
        position,
        plan=None
    ):
        """
        Ocenia zgodność kandydata z preferencjami
        użytkownika oraz pozostałą częścią planu.
        """

        if plan is None or plan.is_empty():

            return {
                "score": 0.5,
                "preferred": False,
                "locked": False,
                "compatible": True,
                "reason": "Brak preferencji"
            }

        preferred_champion = plan.get_champion(
            position
        )

        preferred = preferred_champion == champion

        locked = plan.is_locked(position)

        # Sprawdzamy zgodność planu po wykonaniu picku.
        simulated_draft = draft.clone()

        simulated_draft.apply_action(champion)

        compatible = plan.is_compatible_with_draft(
            simulated_draft
        )

        # Preferowany bohater na właściwej pozycji.
        if preferred:

            score = 1.0 if locked else 0.9

            reason = "Preferowany bohater"

        # Bohater zaplanowany na innej pozycji.
        elif champion in plan.get_planned_champions():

            score = 0.2

            reason = "Bohater zaplanowany na innej pozycji"

        # Użytkownik nie określił preferencji.
        elif preferred_champion is None:

            score = 0.7 if compatible else 0.3

            reason = "Uzupełnienie planu"

        else:

            status = plan.get_champion_status(
                draft,
                position
            )

            if status in (
                "banned",
                "enemy_picked",
                "unavailable"
            ):

                score = 0.5 if locked else 0.8

                reason = "Alternatywa niedostępnego bohatera"

            elif locked:

                score = 0.0

                reason = "Konflikt z zablokowaną preferencją"

            else:

                score = 0.3

                reason = "Alternatywa preferowanego bohatera"

        # Obniżamy ocenę, jeśli pick uniemożliwia
        # realizację pozostałej części planu.
        if not compatible:

            score *= 0.75

        return {
            "score": self.clamp(score),
            "preferred": preferred,
            "locked": locked,
            "compatible": compatible,
            "reason": reason
        }

    # ==================================================
    # ANALIZA SYNERGII
    # ==================================================

    def evaluate_synergy(
        self,
        champion,
        own_picks,
        planned_allies=None
    ):
        """
        Ocenia historyczną skuteczność bohatera
        w połączeniu z sojusznikami.

        Faktycznie wybrany sojusznik otrzymuje wagę 1.
        Planowany sojusznik otrzymuje wagę 0.5.
        """

        if planned_allies is None:
            planned_allies = []

        records = []

        used_champions = {champion}

        for ally in own_picks:

            if ally in used_champions:
                continue

            statistic = self.statistics.get_synergy(
                champion,
                ally
            )

            records.append({
                "champion": ally,
                "source": "picked",
                "weight": 1.0,
                **statistic
            })

            used_champions.add(ally)

        for ally in planned_allies:

            if ally in used_champions:
                continue

            statistic = self.statistics.get_synergy(
                champion,
                ally
            )

            records.append({
                "champion": ally,
                "source": "planned",
                "weight": 0.5,
                **statistic
            })

            used_champions.add(ally)

        if not records:

            return {
                "score": 0.5,
                "average_games": 0.0,
                "details": []
            }

        total_weight = sum(
            record["weight"]
            for record in records
        )

        score = sum(
            record["win_rate"] * record["weight"]
            for record in records
        ) / total_weight

        average_games = sum(
            record["games"] * record["weight"]
            for record in records
        ) / total_weight

        return {
            "score": float(score),
            "average_games": float(average_games),
            "details": records
        }

    # ==================================================
    # ANALIZA COUNTER PICKÓW
    # ==================================================

    def evaluate_counters(
        self,
        champion,
        enemy_picks
    ):
        """
        Ocenia historyczną skuteczność kandydata
        przeciwko faktycznie wybranym przeciwnikom.

        Statystyki nie są ograniczone do pojedynków
        na tej samej linii.
        """

        records = []

        for enemy in enemy_picks:

            statistic = self.statistics.get_counter(
                champion,
                enemy
            )

            records.append({
                "champion": enemy,
                **statistic
            })

        score, average_games = (
            self.statistics.average_statistics(
                records
            )
        )

        return {
            "score": float(score),
            "average_games": float(average_games),
            "details": records
        }

    # ==================================================
    # PICK PREDICTOR
    # ==================================================

    def get_pick_probabilities(self, draft):
        """
        Pobiera prawdopodobieństwa wyboru wszystkich
        dostępnych klas modelu Pick Predictor.

        Nie ograniczamy wyników do TOP 10.
        """

        predictions = self.manager.predict_pick(
            draft,
            top_k=len(draft.champions)
        )

        return {
            item["champion"]: item["probability"]
            for item in predictions
        }

    def evaluate_pick_probability(
        self,
        champion,
        probabilities
    ):
        """
        Normalizuje prawdopodobieństwo picku względem
        najbardziej prawdopodobnego dostępnego wyboru.

        Zachowuje również oryginalne prawdopodobieństwo.
        """

        probability = probabilities.get(
            champion,
            0.0
        )

        maximum = max(
            probabilities.values(),
            default=0.0
        )

        if maximum > 0:

            score = probability / maximum

        else:

            score = 0.5

        return {
            "score": self.clamp(score),
            "probability": float(probability),
            "probability_percent": float(
                probability * 100
            )
        }

    # ==================================================
    # WIN PREDICTOR
    # ==================================================

    def evaluate_win_change(
        self,
        draft,
        side,
        champion,
        current_win_probability
    ):
        """
        Symuluje wykonanie pojedynczego picku.

        Porównuje wynik Win Predictor przed i po ruchu.
        Oryginalny stan draftu pozostaje bez zmian.
        """

        simulated_draft = draft.clone()

        simulated_draft.apply_action(champion)

        predicted_probability = (
            self.manager.predict_win(
                simulated_draft
            )[side]
        )

        difference = (
            predicted_probability
            - current_win_probability
        )

        # Zmiana o 5 punktów procentowych odpowiada
        # skrajnej wartości składnika oceny.
        score = self.clamp(
            0.5 + difference / 0.10
        )

        return {
            "score": score,
            "before": float(
                current_win_probability
            ),
            "after": float(
                predicted_probability
            ),
            "difference": float(difference),
            "difference_pp": float(
                difference * 100
            )
        }

    # ==================================================
    # OCENA STRATEGICZNA
    # ==================================================

    def calculate_score(self, components):
        """
        Oblicza ważoną ocenę strategiczną
        w zakresie od 0 do 100.
        """

        score = sum(
            self.weights[name]
            * self.clamp(components[name]["score"])
            for name in self.weights
        )

        return round(score * 100, 4)

    def evaluate_candidate(
        self,
        draft,
        side,
        champion,
        position,
        plan,
        pick_probabilities,
        current_win_probability,
        win_evaluation=None
    ):
        """
        Oblicza wszystkie składniki oceny kandydata
        na wskazanej pozycji.
        """

        own_picks = draft.get_team_picks(side)

        enemy_side = self.role_engine.get_opponent_side(
            side
        )

        enemy_picks = draft.get_team_picks(
            enemy_side
        )

        planned_allies = (
            self.get_compatible_planned_allies(
                draft,
                side,
                champion,
                position,
                plan
            )
        )

        if win_evaluation is None:

            win_evaluation = self.evaluate_win_change(
                draft,
                side,
                champion,
                current_win_probability
            )

        components = {
            "champion": self.evaluate_champion(
                champion
            ),

            "synergy": self.evaluate_synergy(
                champion,
                own_picks,
                planned_allies
            ),

            "counter": self.evaluate_counters(
                champion,
                enemy_picks
            ),

            "plan": self.evaluate_plan(
                draft,
                side,
                champion,
                position,
                plan
            ),

            "pick_prediction": (
                self.evaluate_pick_probability(
                    champion,
                    pick_probabilities
                )
            ),

            "win_prediction": win_evaluation
        }

        return {
            "champion": champion,
            "position": position,
            "side": side,

            "score": self.calculate_score(
                components
            ),

            "pick_probability": (
                components["pick_prediction"]
                ["probability"]
            ),

            "win_probability": (
                components["win_prediction"]
                ["after"]
            ),

            "win_change_pp": (
                components["win_prediction"]
                ["difference_pp"]
            ),

            "planned_allies": planned_allies,

            "components": components
        }

    # ==================================================
    # GENEROWANIE REKOMENDACJI
    # ==================================================

    def recommend(
        self,
        draft,
        side,
        plan=None,
        position=None,
        top_k=10
    ):
        """
        Generuje ranking rekomendowanych picków.

        Każdy bohater jest oceniany na wszystkich
        dostępnych dla niego pozycjach.

        Do końcowego rankingu trafia jego najlepiej
        oceniona pozycja.
        """

        if top_k < 1:
            raise ValueError(
                "top_k musi być większe od zera"
            )

        candidates = self.get_candidates(
            draft,
            side,
            plan,
            position
        )

        if not candidates:
            return []

        # Predykcje wykonujemy tylko raz dla całego rankingu.
        pick_probabilities = (
            self.get_pick_probabilities(draft)
        )

        current_win_probability = (
            self.manager.predict_win(draft)[side]
        )

        recommendations = []

        for candidate in candidates:

            champion = candidate["champion"]

            position_results = []

            # Win Predictor nie rozróżnia pozycji.
            # Nie wykonujemy tej samej predykcji
            # wielokrotnie dla flex picka.
            win_evaluation = self.evaluate_win_change(
                draft,
                side,
                champion,
                current_win_probability
            )

            for candidate_position in candidate["positions"]:

                result = self.evaluate_candidate(
                    draft=draft,
                    side=side,
                    champion=champion,
                    position=candidate_position,
                    plan=plan,
                    pick_probabilities=pick_probabilities,
                    current_win_probability=(
                        current_win_probability
                    ),
                    win_evaluation=win_evaluation
                )

                position_results.append(result)

            position_results.sort(
                key=lambda item: (
                    -item["score"],
                    POSITIONS.index(item["position"])
                )
            )

            best_result = position_results[0]

            best_result["possible_positions"] = (
                candidate["positions"]
            )

            best_result["position_scores"] = {
                item["position"]: item["score"]
                for item in position_results
            }

            recommendations.append(best_result)

        recommendations.sort(
            key=lambda item: (
                -item["score"],
                item["champion"]
            )
        )

        return recommendations[:top_k]

    def recommend_for_position(
        self,
        draft,
        side,
        position,
        plan=None,
        top_k=10
    ):
        """
        Generuje rekomendacje wyłącznie dla jednej
        wskazanej pozycji.
        """

        return self.recommend(
            draft=draft,
            side=side,
            plan=plan,
            position=position,
            top_k=top_k
        )