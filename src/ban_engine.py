class BanEngine:
    """
    Silnik rekomendacji banów.

    Łączy:
    - przewidywania przyszłych picków przeciwnika,
    - historyczne statystyki bohaterów,
    - statystyki counter picków,
    - synergie bohaterów,
    - planowaną kompozycję użytkownika,
    - przewidywania Win Predictora.
    """

    FIRST_PHASE_WEIGHTS = {
        "intent": 0.30,
        "picked_threat": 0.00,
        "planned_threat": 0.40,
        "enemy_synergy": 0.00,
        "champion_strength": 0.25,
        "win_prediction": 0.05
    }

    SECOND_PHASE_WEIGHTS = {
        "intent": 0.25,
        "picked_threat": 0.25,
        "planned_threat": 0.20,
        "enemy_synergy": 0.15,
        "champion_strength": 0.10,
        "win_prediction": 0.05
    }

    POSITIONS = (
        "top",
        "jng",
        "mid",
        "bot",
        "sup"
    )

    def __init__(self, manager):

        self.manager = manager

        self.statistics = (
            manager.champion_statistics
        )

        self.role_engine = manager.role_engine

    @staticmethod
    def clamp(value, minimum=0.0, maximum=1.0):
        """Ogranicza wartość do wskazanego przedziału."""

        return max(minimum, min(maximum, value))

    @staticmethod
    def get_opponent_side(side):
        """Zwraca stronę przeciwnika."""

        if side == "blue":
            return "red"

        if side == "red":
            return "blue"

        raise ValueError(f"Niepoprawna strona: {side}")

    def validate_request(self, draft, side, plan=None):
        """Sprawdza, czy możemy rekomendować ban."""

        self.get_opponent_side(side)

        if draft.is_finished():
            raise ValueError("Draft został zakończony")

        action = draft.get_next_action()

        if action["action"] != "ban":
            raise ValueError(
                "Aktualny ruch nie jest banem"
            )

        if action["side"] != side:
            raise ValueError(
                "Aktualnie ruch należy do innej drużyny"
            )

        if plan is not None and plan.side != side:
            raise ValueError(
                "Plan należy do innej drużyny"
            )

    def get_phase(self, draft):
        """Rozpoznaje aktualną fazę banowania."""

        action = draft.get_next_action()

        if action is None or action["action"] != "ban":
            raise ValueError("Brak aktualnej fazy banów")

        if action["step"] <= 6:
            return 1

        return 2

    def get_weights(
        self,
        phase,
        has_picked_champions,
        has_planned_champions,
        has_enemy_champions,
        has_intent=True
    ):
        """
        Usuwa wagi niedostępnych czynników,
        a następnie normalizuje pozostałe do 1.
        """

        if phase == 1:

            weights = self.FIRST_PHASE_WEIGHTS.copy()

        elif phase == 2:

            weights = self.SECOND_PHASE_WEIGHTS.copy()

        else:

            raise ValueError("Niepoprawna faza banów")

        if not has_picked_champions:
            weights["picked_threat"] = 0.0

        if not has_planned_champions:
            weights["planned_threat"] = 0.0

        if not has_enemy_champions:
            weights["enemy_synergy"] = 0.0

        if not has_intent:
            weights["intent"] = 0.0

        total = sum(weights.values())

        return {
            name: value / total
            for name, value in weights.items()
        }

    def get_protected_champions(self, plan=None):
        """
        Zwraca bohaterów, których użytkownik
        planuje wybrać.

        Chronimy również bohaterów preferowanych,
        którzy nie zostali oznaczeni jako locked.
        """

        if plan is None:
            return set()

        return set(plan.get_planned_champions())

    def get_planned_champions(
        self,
        draft,
        side,
        plan=None
    ):
        """
        Zwraca planowane, nadal dostępne picki.

        Nie uwzględniamy ponownie postaci,
        które już znajdują się w naszej drużynie.
        """

        if plan is None:
            return []

        unavailable = draft.get_unavailable_champions()

        picked = set(draft.get_team_picks(side))

        return sorted(
            champion
            for champion in self.get_protected_champions(plan)
            if champion not in unavailable
            and champion not in picked
        )

    def get_candidates(
        self,
        draft,
        side,
        plan=None,
        opponent_locked_roles=None
    ):
        """
        Zwraca legalnych kandydatów do zbanowania.

        Odrzucamy:
        - wybranych bohaterów,
        - zbanowanych bohaterów,
        - nasze planowane picki,
        - bohaterów niepasujących do wolnych
          pozycji przeciwnika.
        """

        self.validate_request(draft, side, plan)

        protected = self.get_protected_champions(plan)

        return sorted(
            self.manager.get_compatible_bans(
                draft=draft,
                side=side,
                planned_champions=protected,
                opponent_locked_roles=opponent_locked_roles
            )
        )

    def get_intent_information(
        self,
        draft,
        side,
        opponent_locked_roles=None
    ):
        """
        Pobiera przewidywane picki przeciwnika
        dla wszystkich dostępnych pozycji.

        Każdy model pozycyjny zwraca osobny rozkład
        prawdopodobieństwa.

        Nie sumujemy prawdopodobieństw różnych
        pozycji, ponieważ nie są to rozłączne
        zdarzenia.
        """

        result = (
            self.manager.predict_role_aware_opponent_intent(
                draft=draft,
                own_side=side,
                top_k=len(self.manager.champions),
                opponent_locked_roles=opponent_locked_roles
            )
        )

        if not result["valid"]:

            raise ValueError(
                "Nie można ustalić poprawnych "
                "pozycji przeciwnika"
            )

        information = {}

        for position, predictions in result["predictions"].items():

            for prediction in predictions:

                champion = prediction["champion"]

                probability = float(
                    prediction["probability"]
                )

                if champion not in information:

                    information[champion] = {
                        "positions": {},
                        "max_probability": 0.0
                    }

                information[champion]["positions"][
                    position
                ] = probability

                information[champion]["max_probability"] = max(
                    information[champion]["max_probability"],
                    probability
                )

        return information

    def calculate_intent_score(
        self,
        champion,
        intent_information,
        maximum_probability
    ):
        """
        Zamienia przewidywanie picku na względną
        ocenę zagrożenia w przedziale 0-1.

        Brak klasy w modelu nie oznacza, że bohater
        na pewno nie zostanie wybrany.
        """

        if maximum_probability <= 0:
            return 0.5

        if champion not in intent_information:
            return 0.5

        probability = intent_information[
            champion
        ]["max_probability"]

        return self.clamp(
            probability / maximum_probability
        )

    def calculate_threat(self, champion, own_champions):
        """
        Oblicza historyczną skuteczność potencjalnego
        picku przeciwnika przeciwko naszym bohaterom.

        ChampionStatistics.get_counter(a, b)
        zwraca skuteczność bohatera a przeciwko b.

        Wysoka wartość oznacza większe zagrożenie
        dla naszej kompozycji.
        """

        records = [
            self.statistics.get_counter(
                champion,
                own_champion
            )
            for own_champion in own_champions
            if champion != own_champion
        ]

        win_rate, samples = (
            self.statistics.average_statistics(records)
        )

        return {
            "score": float(win_rate),
            "average_samples": float(samples),
            "matchups": [
                {
                    "champion": own_champion,
                    **self.statistics.get_counter(
                        champion,
                        own_champion
                    )
                }
                for own_champion in own_champions
                if champion != own_champion
            ]
        }

    def calculate_enemy_synergy(
        self,
        champion,
        enemy_champions
    ):
        """
        Sprawdza, jak dobrze bohater historycznie
        współpracował z aktualnymi pickami przeciwnika.
        """

        records = [
            self.statistics.get_synergy(
                champion,
                enemy_champion
            )
            for enemy_champion in enemy_champions
        ]

        win_rate, samples = (
            self.statistics.average_statistics(records)
        )

        return {
            "score": float(win_rate),
            "average_samples": float(samples)
        }

    def calculate_champion_strength(self, champion):
        """
        Pobiera wygładzony historyczny win rate
        bohatera ze zbioru treningowego.
        """

        record = self.statistics.get_champion(champion)

        return {
            "score": float(record["win_rate"]),
            "games": int(record["games"])
        }

    def calculate_win_impact(
        self,
        draft,
        side,
        champion,
        current_probability
    ):
        """
        Symuluje wykonanie bana na kopii draftu.

        Wynik oznacza zmianę predykcji modelu,
        a nie potwierdzony przyczynowy wpływ bana.
        """

        simulated_draft = draft.clone()

        simulated_draft.apply_action(champion)

        new_probability = self.manager.predict_win(
            simulated_draft
        )[side]

        difference = (
            new_probability - current_probability
        )

        score = self.clamp(
            0.5 + difference / 0.10
        )

        return {
            "score": float(score),
            "before": float(current_probability),
            "after": float(new_probability),
            "difference_pp": float(difference * 100)
        }

    def calculate_own_synergy(
        self,
        champion,
        own_champions
    ):
        """
        Sprawdza, czy banowany bohater mógłby być
        również wartościowym uzupełnieniem naszej
        kompozycji.

        Jest to pomocnicza informacja o koszcie bana.
        """

        records = [
            self.statistics.get_synergy(
                champion,
                own_champion
            )
            for own_champion in own_champions
            if champion != own_champion
        ]

        win_rate, samples = (
            self.statistics.average_statistics(records)
        )

        return {
            "score": float(win_rate),
            "average_samples": float(samples)
        }

    def calculate_score(self, components, weights):
        """Oblicza ważoną ocenę bana w skali 0-100."""

        score = sum(
            components[name] * weight
            for name, weight in weights.items()
        )

        return float(self.clamp(score) * 100)

    def generate_reasons(self, recommendation):
        """
        Tworzy wyjaśnienia rekomendacji.

        Progi są heurystykami i można je później
        dostosować bez ponownego trenowania modeli.
        """

        reasons = []
        warnings = []

        components = recommendation["components"]

        weights = recommendation["weights"]

        if (
            recommendation["intent_known"]
            and components["intent"] >= 0.7
        ):

            reasons.append(
                "Jeden z bardziej prawdopodobnych "
                "przyszłych picków przeciwnika."
            )

        if (
            weights["picked_threat"] > 0
            and components["picked_threat"] >= 0.53
        ):

            reasons.append(
                "Historycznie skuteczny przeciwko "
                "naszym aktualnym pickom."
            )

        if (
            weights["planned_threat"] > 0
            and components["planned_threat"] >= 0.53
        ):

            reasons.append(
                "Historycznie skuteczny przeciwko "
                "naszym planowanym pickom."
            )

        if (
            weights["enemy_synergy"] > 0
            and components["enemy_synergy"] >= 0.53
        ):

            reasons.append(
                "Dobrze współpracował historycznie "
                "z pickami przeciwnika."
            )

        if components["champion_strength"] >= 0.55:

            reasons.append(
                "Wysoki wygładzony historyczny win rate."
            )

        own_synergy = recommendation["own_synergy"]

        if (
            recommendation["own_candidate_roles"]
            and own_synergy["score"] >= 0.55
            and own_synergy["average_samples"] >= 20
        ):

            warnings.append(
                "Ban może również pozbawić nas "
                "wartościowej alternatywy do własnej "
                "kompozycji."
            )

        if not recommendation["intent_known"]:

            warnings.append(
                "Brak bezpośredniej predykcji "
                "tego bohatera w modelu pozycyjnym."
            )

        if not reasons:

            reasons.append(
                "Ocena wynika z połączenia "
                "dostępnych czynników."
            )

        return reasons, warnings

    def recommend(
        self,
        draft,
        side,
        plan=None,
        top_k=10,
        opponent_locked_roles=None
    ):
        """
        Główna metoda silnika rekomendacji banów.

        Zwraca posortowaną listę kandydatów
        wraz z ocenami i uzasadnieniami.

        Nie modyfikuje przekazanego draftu.
        """

        self.validate_request(draft, side, plan)

        if top_k < 1:
            raise ValueError(
                "top_k musi być większe od zera"
            )

        phase = self.get_phase(draft)

        enemy_side = self.get_opponent_side(side)

        own_picks = draft.get_team_picks(side)

        enemy_picks = draft.get_team_picks(enemy_side)

        planned_picks = self.get_planned_champions(
            draft,
            side,
            plan
        )

        candidates = self.get_candidates(
            draft,
            side,
            plan,
            opponent_locked_roles
        )

        if not candidates:
            return []

        # Predykcje przeciwnika obliczamy tylko raz,
        # zamiast wykonywać predykcję dla każdego bana.

        intent_information = self.get_intent_information(
            draft,
            side,
            opponent_locked_roles
        )

        maximum_probability = max(
            (
                item["max_probability"]
                for item in intent_information.values()
            ),
            default=0.0
        )

        weights = self.get_weights(
            phase=phase,
            has_picked_champions=bool(own_picks),
            has_planned_champions=bool(planned_picks),
            has_enemy_champions=bool(enemy_picks),
            has_intent=maximum_probability > 0
        )

        current_probability = self.manager.predict_win(
            draft
        )[side]

        own_locked_roles = (
            plan.get_picked_locked_roles(draft)
            if plan is not None
            else None
        )

        own_composition = sorted(
            set(own_picks) | set(planned_picks)
        )

        recommendations = []

        for champion in candidates:

            # Pozycje, które bohater może jeszcze
            # obsadzić u przeciwnika.

            candidate_roles = (
                self.role_engine.get_candidate_roles(
                    enemy_picks,
                    champion,
                    locked_roles=opponent_locked_roles
                )
            )

            if not candidate_roles:
                continue

            intent = intent_information.get(
                champion,
                {
                    "positions": {},
                    "max_probability": 0.0
                }
            )

            intent_score = self.calculate_intent_score(
                champion,
                intent_information,
                maximum_probability
            )

            picked_threat = self.calculate_threat(
                champion,
                own_picks
            )

            planned_threat = self.calculate_threat(
                champion,
                planned_picks
            )

            enemy_synergy = self.calculate_enemy_synergy(
                champion,
                enemy_picks
            )

            champion_strength = (
                self.calculate_champion_strength(champion)
            )

            win_impact = self.calculate_win_impact(
                draft,
                side,
                champion,
                current_probability
            )

            own_synergy = self.calculate_own_synergy(
                champion,
                own_composition
            )

            # Sprawdzamy także, czy sami moglibyśmy
            # jeszcze wykorzystać tę postać.

            own_candidate_roles = (
                self.role_engine.get_candidate_roles(
                    own_picks,
                    champion,
                    locked_roles=own_locked_roles
                )
            )

            components = {
                "intent": intent_score,
                "picked_threat": picked_threat["score"],
                "planned_threat": planned_threat["score"],
                "enemy_synergy": enemy_synergy["score"],
                "champion_strength": champion_strength["score"],
                "win_prediction": win_impact["score"]
            }

            recommendation = {
                "champion": champion,
                "side": side,
                "phase": phase,

                "score": self.calculate_score(
                    components,
                    weights
                ),

                "candidate_roles": candidate_roles,

                "intent_known": (
                    champion in intent_information
                ),

                "intent_probability": (
                    intent["max_probability"]
                ),

                "intent_by_position": intent["positions"],

                "components": components,

                "weights": weights.copy(),

                "picked_threat": picked_threat,

                "planned_threat": planned_threat,

                "enemy_synergy": enemy_synergy,

                "champion_strength": champion_strength,

                "win_impact": win_impact,

                "own_synergy": own_synergy,

                "own_candidate_roles": own_candidate_roles
            }

            reasons, warnings = self.generate_reasons(
                recommendation
            )

            recommendation["reasons"] = reasons

            recommendation["warnings"] = warnings

            recommendations.append(recommendation)

        recommendations.sort(
            key=lambda item: (
                -item["score"],
                item["champion"]
            )
        )

        return recommendations[:top_k]

    def evaluate_ban(
        self,
        draft,
        side,
        champion,
        plan=None,
        opponent_locked_roles=None
    ):
        """
        Ocenia konkretny ban wskazany przez użytkownika.

        Pozwala wyjaśnić również, dlaczego silnik
        nie rekomenduje określonej postaci.
        """

        self.validate_request(draft, side, plan)

        if champion not in self.manager.champions:

            raise ValueError(
                f"Nieznany bohater: {champion}"
            )

        if champion in draft.get_unavailable_champions():

            return {
                "champion": champion,
                "legal": False,
                "recommended": False,
                "warnings": [
                    "Bohater został już wybrany "
                    "lub zbanowany."
                ]
            }

        if champion in self.get_protected_champions(plan):

            return {
                "champion": champion,
                "legal": True,
                "recommended": False,
                "warnings": [
                    "Ban koliduje z naszą "
                    "planowaną kompozycją."
                ]
            }

        candidates = self.get_candidates(
            draft,
            side,
            plan,
            opponent_locked_roles
        )

        if champion not in candidates:

            return {
                "champion": champion,
                "legal": True,
                "recommended": False,
                "warnings": [
                    "Bohater nie pasuje do dostępnych "
                    "pozycji przeciwnika."
                ]
            }

        recommendations = self.recommend(
            draft=draft,
            side=side,
            plan=plan,
            top_k=len(self.manager.champions),
            opponent_locked_roles=opponent_locked_roles
        )

        for rank, recommendation in enumerate(
            recommendations,
            start=1
        ):

            if recommendation["champion"] == champion:

                return {
                    **recommendation,
                    "legal": True,
                    "recommended": rank <= 10,
                    "rank": rank
                }

        raise ValueError(
            "Nie udało się obliczyć oceny bana"
        )