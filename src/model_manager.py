from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

from src.champion_statistics import ChampionStatistics
from src.draft_intent import DraftIntentPredictor
from src.role_engine import RoleEngine

from src.draft_state import (
    DraftState,
    DRAFT_ORDER,
    EMPTY
)


class ModelManager:
    """
    Centralny moduł zarządzający modelami ML,
    statystykami oraz analizą pozycji bohaterów.
    """

    def __init__(self, models_dir=None):

        if models_dir is None:
            models_dir = (
                Path(__file__).resolve().parent.parent
                / "models"
            )

        self.models_dir = Path(models_dir)

        # Wczytanie zapisanych modeli.
        self.win_bundle = self.load_bundle(
            "win_predictor.joblib"
        )

        self.pick_bundle = self.load_bundle(
            "pick_predictor.joblib"
        )

        self.ban_bundle = self.load_bundle(
            "ban_predictor.joblib"
        )

        self.win_model = self.win_bundle["model"]
        self.pick_model = self.pick_bundle["model"]
        self.ban_model = self.ban_bundle["model"]

        # Hybrydowy predyktor przyszłych picków.
        self.draft_intent = DraftIntentPredictor(
            model_path=(
                self.models_dir
                / "draft_intent_predictor.joblib"
            )
        )

        self.champions = self.win_bundle["champions"]
        self.champion_roles = self.win_bundle["champion_roles"]
        self.statistics = self.win_bundle["statistics"]

        # Moduł historycznych statystyk.
        self.champion_statistics = ChampionStatistics(
            statistics=self.statistics,
            alpha=self.win_bundle["smoothing_alpha"],
            prior=self.win_bundle["smoothing_prior"]
        )

        # Silnik analizowania pozycji bohaterów.
        self.role_engine = RoleEngine(
            self.champion_roles
        )

        self.validate_bundles()

    # ==================================================
    # WCZYTYWANIE I WALIDACJA MODELI
    # ==================================================

    def load_bundle(self, filename):
        """Wczytuje zapisany pakiet modelu."""

        path = self.models_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Nie znaleziono modelu: {path}"
            )

        return joblib.load(path)

    def validate_bundles(self):
        """
        Sprawdza zgodność konfiguracji wszystkich modeli.
        """

        bundles = {
            "Win Predictor": self.win_bundle,
            "Pick Predictor": self.pick_bundle,
            "Ban Predictor": self.ban_bundle,
            "Draft Intent Predictor": self.draft_intent.bundle
        }

        for model_name, bundle in bundles.items():

            if set(bundle["champions"]) != set(
                self.champions
            ):
                raise ValueError(
                    f"{model_name}: niezgodne listy bohaterów"
                )

            if list(bundle["draft_order"]) != DRAFT_ORDER:
                raise ValueError(
                    f"{model_name}: niezgodna kolejność draftu"
                )

            if bundle["champion_roles"] != self.champion_roles:
                raise ValueError(
                    f"{model_name}: niezgodne pozycje bohaterów"
                )

    def get_model_info(self):
        """Zwraca informacje o wykorzystywanych modelach."""

        return {
            "win": {
                "name": self.win_bundle["model_name"],
                "test_metrics": self.win_bundle["test_metrics"]
            },

            "pick": {
                "name": self.pick_bundle["model_name"],
                "test_metrics": self.pick_bundle["test_metrics"]
            },

            "ban": {
                "name": self.ban_bundle["model_name"],
                "test_metrics": self.ban_bundle["test_metrics"]
            },

            "intent": {
                "name": self.draft_intent.model_name,
                "early_models": dict(
                    self.draft_intent.early_model_names
                ),
                "late_models": dict(
                    self.draft_intent.late_model_names
                )
            }
        }

    # ==================================================
    # ZARZĄDZANIE STANEM DRAFTU
    # ==================================================

    def create_draft(self, blue_first_pick=True):
        """Tworzy nowy, pusty draft."""

        return DraftState(
            champions=self.champions,
            blue_first_pick=blue_first_pick
        )

    # ==================================================
    # PICK PREDICTOR I BAN PREDICTOR
    # ==================================================

    def filter_probabilities(
        self,
        draft,
        classes,
        probabilities
    ):
        """
        Usuwa niedostępnych bohaterów z rozkładu
        prawdopodobieństwa i normalizuje wyniki.
        """

        unavailable = draft.get_unavailable_champions()

        filtered = np.array(
            probabilities,
            dtype=float
        ).copy()

        available_mask = np.array([
            champion not in unavailable
            for champion in classes
        ], dtype=bool)

        filtered[~available_mask] = 0.0

        total = filtered.sum()

        if total > 0:
            filtered /= total

        else:
            if not available_mask.any():
                raise ValueError(
                    "Brak dostępnych klas modelu"
                )

            filtered[available_mask] = (
                1.0 / available_mask.sum()
            )

        return filtered

    def predict_action(self, model, draft, top_k=10):
        """
        Wspólna metoda predykcji następnego picku
        lub bana.
        """

        if draft.is_finished():
            raise ValueError(
                "Draft został zakończony"
            )

        if top_k < 1:
            raise ValueError(
                "top_k musi być większe od zera"
            )

        input_data = pd.DataFrame([
            draft.to_action_input()
        ])

        probabilities = model.predict_proba(
            input_data
        )[0]

        classes = model.classes_

        probabilities = self.filter_probabilities(
            draft,
            classes,
            probabilities
        )

        unavailable = draft.get_unavailable_champions()

        predictions = [
            {
                "champion": champion,
                "probability": float(probability)
            }
            for champion, probability in zip(
                classes,
                probabilities
            )
            if champion not in unavailable
        ]

        predictions.sort(
            key=lambda item: (
                -item["probability"],
                item["champion"]
            )
        )

        return predictions[:top_k]

    def predict_pick(self, draft, top_k=10):
        """Przewiduje następnego picka."""

        next_action = draft.get_next_action()

        if (
            next_action is None
            or next_action["action"] != "pick"
        ):
            raise ValueError(
                "Aktualny ruch nie jest pickiem"
            )

        return self.predict_action(
            self.pick_model,
            draft,
            top_k
        )

    def predict_ban(self, draft, top_k=10):
        """
        Przewiduje następnego bana.

        Model pozostaje pomocniczym narzędziem
        wykorzystywanym podczas symulacji draftu.
        """

        next_action = draft.get_next_action()

        if (
            next_action is None
            or next_action["action"] != "ban"
        ):
            raise ValueError(
                "Aktualny ruch nie jest banem"
            )

        return self.predict_action(
            self.ban_model,
            draft,
            top_k
        )

    def predict_next_action(self, draft, top_k=10):
        """Automatycznie wybiera model następnego ruchu."""

        next_action = draft.get_next_action()

        if next_action is None:
            return []

        if next_action["action"] == "pick":
            return self.predict_pick(draft, top_k)

        return self.predict_ban(draft, top_k)

    # ==================================================
    # DRAFT INTENT PREDICTOR
    # ==================================================

    def predict_position_intent(
        self,
        draft,
        side,
        position,
        top_k=5,
        allowed_champions=None
    ):
        """Przewiduje przyszłe picki na jednej pozycji."""

        return self.draft_intent.predict_position(
            draft=draft,
            side=side,
            position=position,
            top_k=top_k,
            allowed_champions=allowed_champions
        )

    def predict_team_intent(
        self,
        draft,
        side,
        top_k=5,
        positions=None,
        allowed_by_position=None
    ):
        """Przewiduje przyszłe picki wskazanej drużyny."""

        return self.draft_intent.predict_team(
            draft=draft,
            side=side,
            top_k=top_k,
            positions=positions,
            allowed_by_position=allowed_by_position
        )

    def predict_opponent_intent(
        self,
        draft,
        own_side,
        top_k=5,
        positions=None,
        allowed_by_position=None
    ):
        """Przewiduje przyszłe picki przeciwnika."""

        return self.draft_intent.predict_opponent(
            draft=draft,
            own_side=own_side,
            top_k=top_k,
            positions=positions,
            allowed_by_position=allowed_by_position
        )

    # ==================================================
    # ROLE ENGINE - ANALIZA KOMPOZYCJI
    # ==================================================

    def analyze_team_roles(
        self,
        draft,
        side,
        locked_roles=None
    ):
        """
        Analizuje aktualne przypisania bohaterów
        wskazanej drużyny do pozycji.
        """

        self.role_engine.validate_side(side)

        picks = draft.get_team_picks(side)

        return self.role_engine.analyze_roles(
            picks,
            locked_roles
        )

    def analyze_opponent_roles(
        self,
        draft,
        own_side,
        locked_roles=None
    ):
        """Analizuje aktualne pozycje przeciwnika."""

        opponent_side = self.role_engine.get_opponent_side(
            own_side
        )

        return self.analyze_team_roles(
            draft=draft,
            side=opponent_side,
            locked_roles=locked_roles
        )

    def get_compatible_picks(
        self,
        draft,
        side,
        locked_roles=None
    ):
        """
        Zwraca dostępnych bohaterów pasujących
        do aktualnej kompozycji drużyny.
        """

        return self.role_engine.get_compatible_picks(
            draft=draft,
            side=side,
            locked_roles=locked_roles
        )

    def get_compatible_bans(
        self,
        draft,
        side,
        planned_champions=None,
        opponent_locked_roles=None
    ):
        """
        Zwraca potencjalnych kandydatów do zbanowania,
        uwzględniając pozycje przeciwnika oraz nasz plan.
        """

        return self.role_engine.get_compatible_bans(
            draft=draft,
            side=side,
            planned_champions=planned_champions,
            opponent_locked_roles=opponent_locked_roles
        )

    # ==================================================
    # DRAFT INTENT + ROLE ENGINE
    # ==================================================

    def predict_role_aware_team_intent(
        self,
        draft,
        side,
        top_k=5,
        locked_roles=None
    ):
        """
        Przewiduje przyszłe picki z uwzględnieniem
        aktualnej kompozycji drużyny.

        Analizuje wyłącznie potencjalnie wolne pozycje
        oraz bohaterów, których można do nich przypisać.

        Zwraca również informację o poprawności analizy,
        aby odróżnić brak wolnych pozycji od sytuacji,
        w której nie udało się rozpoznać kompozycji.
        """

        self.role_engine.validate_side(side)

        if top_k < 1:
            raise ValueError(
                "top_k musi być większe od zera"
            )

        analysis = self.analyze_team_roles(
            draft=draft,
            side=side,
            locked_roles=locked_roles
        )

        # Nie udało się znaleźć poprawnego przypisania.
        # Nie interpretujemy tego jako braku zagrożeń.
        if not analysis["valid"]:
            return {
                "side": side,
                "valid": False,
                "status": "invalid_composition",
                "role_analysis": analysis,
                "predictions": {}
            }

        # Po zakończeniu draftu nie ma przyszłych picków.
        if draft.is_finished():
            return {
                "side": side,
                "valid": True,
                "status": "finished",
                "role_analysis": analysis,
                "predictions": {}
            }

        # Przygotowanie kandydatów dla każdej pozycji.
        allowed_by_position = (
            self.role_engine.get_allowed_by_position(
                draft=draft,
                side=side,
                locked_roles=locked_roles
            )
        )

        positions = list(
            allowed_by_position.keys()
        )

        # Drużyna posiada już kompletną kompozycję.
        if not positions:
            return {
                "side": side,
                "valid": True,
                "status": "complete_composition",
                "role_analysis": analysis,
                "predictions": {}
            }

        # Predykcja wyłącznie dla dostępnych pozycji.
        predictions = self.predict_team_intent(
            draft=draft,
            side=side,
            top_k=top_k,
            positions=positions,
            allowed_by_position=allowed_by_position
        )

        return {
            "side": side,
            "valid": True,
            "status": "active",
            "role_analysis": analysis,
            "predictions": predictions
        }

    def predict_role_aware_opponent_intent(
        self,
        draft,
        own_side,
        top_k=5,
        opponent_locked_roles=None
    ):
        """
        Przewiduje przyszłe picki przeciwnika,
        uwzględniając jego aktualną kompozycję.

        Metoda będzie wykorzystywana przez BanEngine.
        """

        opponent_side = self.role_engine.get_opponent_side(
            own_side
        )

        return self.predict_role_aware_team_intent(
            draft=draft,
            side=opponent_side,
            top_k=top_k,
            locked_roles=opponent_locked_roles
        )

    # ==================================================
    # WIN PREDICTOR - KODOWANIE DRAFTU
    # ==================================================

    def encode_win_draft(self, draft):
        """
        Koduje aktualny draft za pomocą Multi-Hot Encoding.
        """

        state = draft.to_win_input()

        encoded_groups = []

        draft_groups = self.win_bundle["draft_groups"]
        encoders = self.win_bundle["multi_hot_encoders"]

        for group_name, columns in draft_groups.items():

            encoder = encoders[group_name]

            known_champions = set(
                encoder.classes_
            )

            champions = [
                state[column]
                for column in columns
                if state[column] != EMPTY
                and state[column] in known_champions
            ]

            encoded = encoder.transform([
                champions
            ])

            encoded_groups.append(encoded)

        numeric_data = np.array([[
            state["step"],
            state["blue_first_pick"]
        ]], dtype=float)

        encoded_groups.append(
            csr_matrix(numeric_data)
        )

        return hstack(
            encoded_groups,
            format="csr"
        )

    def encode_win_statistics(self, draft):
        """
        Oblicza i skaluje dodatkowe cechy statystyczne.
        """

        features = (
            self.champion_statistics
            .calculate_draft_features(draft)
        )

        columns = self.win_bundle[
            "stat_feature_columns"
        ]

        feature_data = pd.DataFrame(
            [features],
            columns=columns
        )

        scaler = self.win_bundle["stat_scaler"]

        scaled_features = scaler.transform(
            feature_data.to_numpy(dtype=float)
        )

        return csr_matrix(scaled_features)

    def prepare_win_features(self, draft):
        """
        Łączy cechy draftu i cechy statystyczne.
        """

        draft_features = self.encode_win_draft(
            draft
        )

        statistic_features = self.encode_win_statistics(
            draft
        )

        features = hstack(
            [
                draft_features,
                statistic_features
            ],
            format="csr"
        )

        if features.shape[1] != self.win_model.n_features_in_:
            raise ValueError(
                "Niepoprawna liczba cech Win Predictor"
            )

        return features

    # ==================================================
    # WIN PREDICTOR - PREDYKCJA
    # ==================================================

    def predict_win(self, draft):
        """
        Szacuje prawdopodobieństwo zwycięstwa obu drużyn.

        Wynik stanowi pomocniczy sygnał statystyczny,
        a nie gwarancję zwycięstwa.
        """

        features = self.prepare_win_features(
            draft
        )

        probabilities = self.win_model.predict_proba(
            features
        )[0]

        class_probabilities = dict(
            zip(
                self.win_model.classes_,
                probabilities
            )
        )

        return {
            "blue": float(class_probabilities[1]),
            "red": float(class_probabilities[0])
        }