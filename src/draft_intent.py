from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.draft_state import DraftState, EMPTY, POSITIONS, SIDES


class DraftIntentPredictor:
    """
    Hybrydowy predyktor potencjalnych wyborów bohaterów.

    Przewiduje przyszłe picki analizowanej drużyny
    na poszczególnych pozycjach.

    W zależności od fazy draftu wykorzystuje:
    - modele Early Intent,
    - modele Early Intent Transfer,
    - statystyczny Popularity Baseline,
    - modele Extended Intent, jeżeli zostały wybrane.
    """

    def __init__(self, model_path=None):

        # Domyślna ścieżka do zapisanego modelu.
        if model_path is None:
            model_path = (
                Path(__file__).resolve().parent.parent
                / "models"
                / "draft_intent_predictor.joblib"
            )

        self.model_path = Path(model_path)

        # Sprawdzenie, czy plik modelu istnieje.
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Nie znaleziono modelu: {self.model_path}"
            )

        # Wczytanie modelu wraz z jego konfiguracją.
        self.bundle = joblib.load(self.model_path)

        self.model_name = self.bundle["model_name"]

        # Modele uczenia maszynowego.
        self.early_models = self.bundle["early_models"]
        self.extended_models = self.bundle["extended_models"]

        # Nazwy modeli wybranych dla poszczególnych pozycji.
        self.early_model_names = self.bundle["early_model_names"]
        self.late_model_names = self.bundle["late_model_names"]

        # Historyczne częstotliwości wyborów bohaterów.
        self.position_frequencies = self.bundle["position_frequencies"]
        self.position_classes = self.bundle["position_classes"]

        # Informacje o bohaterach i pozycjach.
        self.positions = list(self.bundle["positions"])
        self.champions = list(self.bundle["champions"])
        self.champion_roles = self.bundle["champion_roles"]

        # Kolumny wykorzystywane przez modele.
        self.categorical_features = self.bundle["categorical_features"]
        self.numeric_features = self.bundle["numeric_features"]

        self.feature_columns = (
            list(self.categorical_features)
            + list(self.numeric_features)
        )

        self.validate_bundle()

    def validate_bundle(self):
        """
        Sprawdza zgodność konfiguracji zapisanego modelu.
        """

        if set(self.positions) != set(POSITIONS):
            raise ValueError("Niezgodne pozycje bohaterów")

        for position in self.positions:

            if position not in self.early_model_names:
                raise ValueError(
                    f"Brak konfiguracji Early Intent: {position}"
                )

            if position not in self.late_model_names:
                raise ValueError(
                    f"Brak konfiguracji Late Intent: {position}"
                )

            if position not in self.position_frequencies:
                raise ValueError(
                    f"Brak statystyk popularności: {position}"
                )

            if position not in self.position_classes:
                raise ValueError(
                    f"Brak klas modelu: {position}"
                )

    def get_model_info(self):
        """
        Zwraca informacje o konfiguracji predyktora.
        """

        return {
            "name": self.model_name,
            "version": self.bundle.get("version"),
            "early_models": self.early_model_names.copy(),
            "late_models": self.late_model_names.copy(),
            "champion_count": len(self.champions)
        }

    def get_opponent_side(self, side):
        """
        Zwraca przeciwną stronę draftu.
        """

        if side not in SIDES:
            raise ValueError(f"Niepoprawna drużyna: {side}")

        return "red" if side == "blue" else "blue"

    def get_phase(self, draft):
        """
        Określa aktualną fazę draftu.

        Early: pierwsza faza banów, kroki 0-6.
        Late: dalsza część draftu, kroki 7-19.
        Finished: zakończony draft.
        """

        if draft.is_finished():
            return "finished"

        if draft.current_step <= 6:
            return "early"

        return "late"

    def prepare_features(self, draft, side):
        """
        Przekształca stan draftu na format wykorzystywany
        podczas treningu modeli Draft Intent.

        Zamiast bezwzględnego podziału blue/red stosujemy
        perspektywę analizowanej drużyny: own/enemy.
        """

        if side not in SIDES:
            raise ValueError(f"Niepoprawna drużyna: {side}")

        enemy_side = self.get_opponent_side(side)

        # Informacja, czy analizowana drużyna posiada first pick.
        if side == "blue":
            own_first_pick = int(draft.blue_first_pick)
        else:
            own_first_pick = int(not draft.blue_first_pick)

        features = {
            "step": draft.current_step,
            "side": side,
            "own_first_pick": own_first_pick
        }

        # Zamiana blue/red na own/enemy.
        for number in range(1, 6):

            features[f"own_pick{number}"] = (
                draft.state[f"{side}_pick{number}"]
            )

            features[f"enemy_pick{number}"] = (
                draft.state[f"{enemy_side}_pick{number}"]
            )

            features[f"own_ban{number}"] = (
                draft.state[f"{side}_ban{number}"]
            )

            features[f"enemy_ban{number}"] = (
                draft.state[f"{enemy_side}_ban{number}"]
            )

        # Zachowanie kolejności kolumn używanej podczas treningu.
        return pd.DataFrame(
            [features],
            columns=self.feature_columns
        )

    def get_selected_model_name(self, draft, position):
        """
        Zwraca nazwę modelu wybranego dla danej pozycji
        oraz aktualnej fazy draftu.
        """

        if position not in self.positions:
            raise ValueError(f"Niepoprawna pozycja: {position}")

        phase = self.get_phase(draft)

        if phase == "early":
            return self.early_model_names[position]

        if phase == "late":
            return self.late_model_names[position]

        return None

    def predict_baseline(self, position):
        """
        Oblicza rozkład prawdopodobieństwa na podstawie
        historycznej popularności bohaterów na danej pozycji.

        Częstotliwości są normalizowane tak jak w notebooku.
        """

        classes = np.asarray(
            self.position_classes[position]
        )

        frequencies = self.position_frequencies[position]

        counts = np.asarray(
            [
                frequencies.get(champion, 0)
                for champion in classes
            ],
            dtype=float
        )

        probabilities = counts.copy()

        probabilities /= probabilities.sum()

        return classes, probabilities

    def predict_early(self, features, position):
        """
        Wykonuje predykcję za pomocą modelu Early Intent.
        """

        model = self.early_models[position]

        # BOT wykorzystuje baseline zamiast klasyfikatora.
        if model is None:
            return self.predict_baseline(position)

        probabilities = model.predict_proba(features)[0]

        return model.classes_, probabilities

    def predict_early_transfer(self, features, position):
        """
        Wykorzystuje model Early Intent w późniejszej
        fazie draftu.

        Model Early Intent był trenowany na krokach 0-6,
        dlatego ograniczamy wartość step do maksymalnie 6.
        """

        transferred_features = features.copy()

        transferred_features["step"] = 6

        return self.predict_early(
            transferred_features,
            position
        )

    def predict_extended(self, features, position):
        """
        Wykonuje predykcję za pomocą Extended Intent.

        Metoda pozostaje dostępna, mimo że obecna
        konfiguracja nie wykorzystuje tych klasyfikatorów.
        """

        model = self.extended_models.get(position)

        if model is None:
            raise ValueError(
                f"Brak modelu Extended Intent: {position}"
            )

        probabilities = model.predict_proba(features)[0]

        return model.classes_, probabilities

    def predict_probabilities(self, draft, side, position):
        """
        Wybiera odpowiednią metodę predykcji.

        Zwraca:
        - klasy bohaterów,
        - prawdopodobieństwa,
        - nazwę wykorzystanego modelu.
        """

        if draft.is_finished():
            raise ValueError("Draft został zakończony")

        model_name = self.get_selected_model_name(
            draft,
            position
        )

        features = self.prepare_features(draft, side)

        if model_name == "Popularity Baseline":

            classes, probabilities = self.predict_baseline(
                position
            )

        elif model_name == "Early Intent Transfer":

            classes, probabilities = self.predict_early_transfer(
                features,
                position
            )

        elif model_name == "Extended Intent":

            classes, probabilities = self.predict_extended(
                features,
                position
            )

        elif model_name in (
            "Own Bans Only",
            "All Bans",
            "Context Only"
        ):

            classes, probabilities = self.predict_early(
                features,
                position
            )

        else:
            raise ValueError(
                f"Nieobsługiwany model: {model_name}"
            )

        return classes, probabilities, model_name

    def filter_probabilities(
        self, draft, classes, probabilities, allowed_champions=None
    ):
        """Filtruje niedostępne klasy i normalizuje pozostałe wyniki.

        None oznacza brak dodatkowego ograniczenia, a pusty zbiór
        oznacza brak dozwolonych kandydatów.
        """
        unavailable = draft.get_unavailable_champions()
        allowed = set(draft.champions) - set(unavailable)

        if allowed_champions is not None:
            allowed.intersection_update(allowed_champions)

        probabilities = np.asarray(probabilities, dtype=float).copy()
        available_mask = np.asarray(
            [champion in allowed for champion in classes], dtype=bool
        )
        probabilities[~available_mask] = 0.0

        if not available_mask.any():
            return probabilities

        total = probabilities.sum()
        if total > 0:
            probabilities /= total
        else:
            # Awaryjny rozkład wyłącznie wśród dozwolonych klas.
            probabilities[available_mask] = 1.0 / available_mask.sum()

        return probabilities

    def predict_position(
        self, draft, side, position, top_k=5, allowed_champions=None
    ):
        """Przewiduje przyszłe picki na jednej pozycji.

        Ograniczenia stosujemy przed sortowaniem i wyborem top_k.
        Prawdopodobieństwa dotyczą pozostałych dozwolonych klas.
        """
        if position not in self.positions:
            raise ValueError(f"Niepoprawna pozycja: {position}")
        if side not in SIDES:
            raise ValueError(f"Niepoprawna drużyna: {side}")
        if top_k < 1:
            raise ValueError("top_k musi być większe od zera")
        if draft.is_finished():
            return []

        classes, probabilities, model_name = self.predict_probabilities(
            draft, side, position
        )
        probabilities = self.filter_probabilities(
            draft, classes, probabilities, allowed_champions
        )

        predictions = []
        for champion, probability in zip(classes, probabilities):
            if probability <= 0:
                continue
            predictions.append({
                "champion": str(champion),
                "position": position,
                "side": side,
                "probability": float(probability),
                "probability_percent": float(probability * 100),
                "model": model_name
            })

        predictions.sort(key=lambda item: (
            -item["probability"], item["champion"]
        ))
        return predictions[:top_k]

    def predict_team(
        self, draft, side, top_k=5, positions=None,
        allowed_by_position=None
    ):
        """Przewiduje picki na wszystkich lub wybranych pozycjach.

        allowed_by_position mapuje pozycje na dozwolonych bohaterów.
        Brak klucza oznacza brak dodatkowego ograniczenia dla roli.
        Pusta lista pozycji oznacza, że nie analizujemy żadnej roli.
        """
        if side not in SIDES:
            raise ValueError(f"Niepoprawna drużyna: {side}")
        if top_k < 1:
            raise ValueError("top_k musi być większe od zera")

        selected = self.positions if positions is None else list(positions)
        restrictions = {} if allowed_by_position is None else allowed_by_position

        for position in list(selected) + list(restrictions):
            if position not in self.positions:
                raise ValueError(f"Niepoprawna pozycja: {position}")

        return {
            position: self.predict_position(
                draft=draft,
                side=side,
                position=position,
                top_k=top_k,
                allowed_champions=restrictions.get(position)
            )
            for position in selected
        }

    def predict_opponent(
        self, draft, own_side, top_k=5, positions=None,
        allowed_by_position=None
    ):
        """Analizuje przeciwnika, przekazując ograniczenia pozycji."""
        return self.predict_team(
            draft=draft,
            side=self.get_opponent_side(own_side),
            top_k=top_k,
            positions=positions,
            allowed_by_position=allowed_by_position
        )
