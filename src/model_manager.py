from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

from src.champion_statistics import ChampionStatistics
from src.draft_intent import DraftIntentPredictor

from src.draft_state import (
    DraftState,
    DRAFT_ORDER,
    EMPTY
)


class ModelManager:
    """
    Centralny moduł zarządzający modelami uczenia maszynowego.

    Odpowiada za:
    - wczytywanie zapisanych modeli,
    - sprawdzanie zgodności ich konfiguracji,
    - przygotowywanie danych wejściowych,
    - wykonywanie predykcji,
    - udostępnianie historycznych statystyk bohaterów.

    Pozostałe moduły aplikacji korzystają z ModelManager,
    zamiast samodzielnie komunikować się z modelami ML.
    """

    def __init__(self, models_dir=None):
        """
        Wczytuje wszystkie modele oraz statystyki.

        models_dir pozwala opcjonalnie wskazać inny katalog
        zawierający zapisane modele.
        """

        if models_dir is None:
            models_dir = (
                Path(__file__).resolve().parent.parent
                / "models"
            )

        self.models_dir = Path(models_dir)

        # Wczytanie pakietów trzech podstawowych modeli.
        self.win_bundle = self.load_bundle(
            "win_predictor.joblib"
        )

        self.pick_bundle = self.load_bundle(
            "pick_predictor.joblib"
        )

        self.ban_bundle = self.load_bundle(
            "ban_predictor.joblib"
        )

        # Pobranie wytrenowanych klasyfikatorów.
        self.win_model = self.win_bundle["model"]
        self.pick_model = self.pick_bundle["model"]
        self.ban_model = self.ban_bundle["model"]

        # Draft Intent posiada własną klasę odpowiedzialną
        # za wybieranie odpowiednich modeli hybrydowych.
        self.draft_intent = DraftIntentPredictor(
            model_path=(
                self.models_dir
                / "draft_intent_predictor.joblib"
            )
        )

        # Wspólna lista bohaterów i ich pozycji.
        self.champions = self.win_bundle["champions"]

        self.champion_roles = self.win_bundle[
            "champion_roles"
        ]

        # Statystyki obliczone wyłącznie na danych treningowych.
        self.statistics = self.win_bundle["statistics"]

        self.champion_statistics = ChampionStatistics(
            statistics=self.statistics,
            alpha=self.win_bundle["smoothing_alpha"],
            prior=self.win_bundle["smoothing_prior"]
        )

        # Sprawdzenie zgodności wszystkich modeli.
        self.validate_bundles()

    # ==================================================
    # WCZYTYWANIE I WALIDACJA MODELI
    # ==================================================

    def load_bundle(self, filename):
        """
        Wczytuje pakiet modelu zapisany przy użyciu joblib.

        Pakiet może zawierać zarówno klasyfikator,
        jak i dodatkowe dane potrzebne do predykcji.
        """

        path = self.models_dir / filename

        if not path.is_file():
            raise FileNotFoundError(
                f"Nie znaleziono modelu: {path}"
            )

        return joblib.load(path)

    def validate_bundles(self):
        """
        Sprawdza, czy wszystkie modele korzystają z tych
        samych bohaterów, pozycji i kolejności draftu.
        """

        bundles = {
            "Win Predictor": self.win_bundle,
            "Pick Predictor": self.pick_bundle,
            "Ban Predictor": self.ban_bundle,
            "Draft Intent Predictor": self.draft_intent.bundle
        }

        for model_name, bundle in bundles.items():

            # Porównujemy zbiory, ponieważ kolejność
            # bohaterów na listach nie ma tutaj znaczenia.
            if set(bundle["champions"]) != set(
                self.champions
            ):
                raise ValueError(
                    f"{model_name}: niezgodne listy bohaterów"
                )

            # Draft Intent nie musi przechowywać kolejności
            # draftu, ponieważ otrzymuje gotowy DraftState.
            if "draft_order" in bundle:
                if list(bundle["draft_order"]) != DRAFT_ORDER:
                    raise ValueError(
                        f"{model_name}: niezgodna kolejność draftu"
                    )

            elif model_name != "Draft Intent Predictor":
                raise ValueError(
                    f"{model_name}: brak kolejności draftu"
                )

            if bundle["champion_roles"] != self.champion_roles:
                raise ValueError(
                    f"{model_name}: niezgodne pozycje bohaterów"
                )

    def get_model_info(self):
        """
        Zwraca informacje o wykorzystywanych modelach.

        Informacje te będzie można wyświetlić w interfejsie
        aplikacji, np. w zakładce dotyczącej modeli ML.
        """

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
        """
        Tworzy nowy, pusty draft.

        blue_first_pick:
            True  - Blue rozpoczyna draft.
            False - Red rozpoczyna draft.
        """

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
        Zeruje prawdopodobieństwa bohaterów, którzy zostali
        już wybrani lub zbanowani.

        Następnie normalizuje pozostałe prawdopodobieństwa,
        aby ich suma ponownie wynosiła 1.
        """

        unavailable = draft.get_unavailable_champions()

        # Kopia tablicy zabezpiecza oryginalne wyniki modelu.
        filtered = np.array(
            probabilities,
            dtype=float
        ).copy()

        # Maska logiczna określa dostępność każdej klasy.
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

            # Rozkład jednostajny w sytuacji, gdy model
            # przypisał wszystkim dostępnym klasom zero.
            filtered[available_mask] = (
                1.0 / available_mask.sum()
            )

        return filtered

    def predict_action(
        self,
        model,
        draft,
        top_k=10
    ):
        """
        Wspólna metoda wykonująca predykcję picku lub bana.

        Zwraca ranking najbardziej prawdopodobnych
        bohaterów dla aktualnego ruchu w drafcie.
        """

        if draft.is_finished():
            raise ValueError(
                "Draft został zakończony"
            )

        if top_k < 1:
            raise ValueError(
                "top_k musi być większe od zera"
            )

        # Przygotowanie danych zgodnych z notebookiem.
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

        # Sortowanie malejąco według prawdopodobieństwa.
        predictions.sort(
            key=lambda item: (
                -item["probability"],
                item["champion"]
            )
        )

        return predictions[:top_k]

    def predict_pick(self, draft, top_k=10):
        """
        Przewiduje następnego picka.

        Metoda może zostać wywołana wyłącznie wtedy,
        gdy następna akcja draftu jest pickiem.
        """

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

        Ban Predictor pozostaje modelem pomocniczym,
        przydatnym m.in. podczas symulowania draftu.

        Predykcja bana nie jest rekomendacją bana.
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
        """
        Automatycznie wybiera Pick Predictor lub
        Ban Predictor na podstawie następnego ruchu.
        """

        next_action = draft.get_next_action()

        if next_action is None:
            return []

        if next_action["action"] == "pick":
            return self.predict_pick(
                draft,
                top_k
            )

        return self.predict_ban(
            draft,
            top_k
        )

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
        """
        Przewiduje przyszłych bohaterów na jednej pozycji.

        W przeciwieństwie do Pick Predictor metoda może
        działać również podczas fazy banowania.

        allowed_champions pozwala ograniczyć kandydatów,
        np. na podstawie przyszłego RoleEngine.
        """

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
        """
        Przewiduje potencjalne wybory wskazanej drużyny
        na wszystkich lub wybranych pozycjach.

        positions:
            Opcjonalna lista analizowanych pozycji.

        allowed_by_position:
            Opcjonalny słownik dostępnych bohaterów
            dla każdej pozycji.
        """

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
        """
        Przewiduje przyszłe wybory przeciwnika.

        Użytkownik podaje własną stronę draftu.
        Draft Intent automatycznie analizuje drugą stronę.

        Metoda będzie wykorzystywana przede wszystkim
        przez silnik rekomendowania banów.
        """

        return self.draft_intent.predict_opponent(
            draft=draft,
            own_side=own_side,
            top_k=top_k,
            positions=positions,
            allowed_by_position=allowed_by_position
        )

    # ==================================================
    # WIN PREDICTOR - PRZYGOTOWANIE DANYCH
    # ==================================================

    def encode_win_draft(self, draft):
        """
        Koduje aktualny draft za pomocą Multi-Hot Encoding.

        Osobno kodujemy:
        - picki Blue,
        - picki Red,
        - bany Blue,
        - bany Red.

        Na końcu dodajemy numer etapu oraz informację
        o drużynie posiadającej first pick.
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

            # Pomijamy puste miejsca i bohaterów,
            # których encoder nie zna z treningu.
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

        # Macierz rzadka ogranicza wykorzystanie pamięci.
        return hstack(
            encoded_groups,
            format="csr"
        )

    def encode_win_statistics(self, draft):
        """
        Oblicza dodatkowe cechy statystyczne:

        - historyczne win rate bohaterów,
        - synergie pomiędzy bohaterami,
        - wyniki przeciwko bohaterom przeciwnika,
        - liczebność prób historycznych.

        Następnie skaluje dane przy użyciu scalera
        zapisanego podczas treningu.
        """

        features = (
            self.champion_statistics
            .calculate_draft_features(draft)
        )

        columns = self.win_bundle[
            "stat_feature_columns"
        ]

        # Zachowujemy dokładną kolejność cech treningowych.
        feature_data = pd.DataFrame(
            [features],
            columns=columns
        )

        scaler = self.win_bundle["stat_scaler"]

        # Scaler był trenowany na tablicy NumPy,
        # dlatego przekazujemy dane w takim samym formacie.
        scaled_features = scaler.transform(
            feature_data.to_numpy(dtype=float)
        )

        return csr_matrix(scaled_features)

    def prepare_win_features(self, draft):
        """
        Łączy zakodowany draft z cechami statystycznymi.

        Aktualny model oczekuje 692 cech:
        680 cech draftu oraz 12 cech statystycznych.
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

        # Kontrola zgodności danych z wytrenowanym modelem.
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

        Klasa 1 oznacza zwycięstwo Blue.
        Klasa 0 oznacza zwycięstwo Red.

        Wynik jest pomocniczym sygnałem statystycznym,
        a nie gwarancją zwycięstwa ani dokładnym pomiarem
        wpływu pojedynczego bohatera na wynik meczu.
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