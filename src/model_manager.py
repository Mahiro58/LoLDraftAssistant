from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from src.champion_statistics import ChampionStatistics

from src.draft_state import (
    DraftState,
    DRAFT_ORDER,
    EMPTY
)

class ModelManager:

    def __init__(self, models_dir=None):

        if models_dir is None:

            models_dir = (
                Path(__file__).resolve().parent.parent
                / "models"
            )

        self.models_dir = Path(models_dir)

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

        self.champions = self.win_bundle["champions"]

        self.champion_roles = self.win_bundle[
            "champion_roles"
        ]

        self.statistics = self.win_bundle[
            "statistics"
        ]

        self.champion_statistics = ChampionStatistics(

            statistics=self.statistics,

            alpha=self.win_bundle["smoothing_alpha"],

            prior=self.win_bundle["smoothing_prior"]

        )

        self.validate_bundles()

    def load_bundle(self, filename):

        path = self.models_dir / filename

        if not path.is_file():

            raise FileNotFoundError(
                f"Nie znaleziono modelu: {path}"
            )

        return joblib.load(path)

    def validate_bundles(self):

        bundles = [
            self.win_bundle,
            self.pick_bundle,
            self.ban_bundle
        ]

        for bundle in bundles:

            if set(bundle["champions"]) != set(
                self.champions
            ):

                raise ValueError(
                    "Niezgodne listy bohaterów"
                )

            if list(bundle["draft_order"]) != DRAFT_ORDER:

                raise ValueError(
                    "Niezgodna kolejność draftu"
                )

            if bundle["champion_roles"] != self.champion_roles:

                raise ValueError(
                    "Niezgodne pozycje bohaterów"
                )

    def get_model_info(self):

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
            }

        }

    def create_draft(self, blue_first_pick=True):

        return DraftState(

            champions=self.champions,

            blue_first_pick=blue_first_pick

        )

    def filter_probabilities(
        self,
        draft,
        classes,
        probabilities
    ):

        unavailable = draft.get_unavailable_champions()

        filtered = np.array(
            probabilities,
            dtype=float
        ).copy()

        available_mask = np.array([

            champion not in unavailable

            for champion in classes

        ])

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

    def predict_action(
        self,
        model,
        draft,
        top_k=10
    ):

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

    def encode_win_draft(self, draft):

        state = draft.to_win_input()

        encoded_groups = []

        draft_groups = self.win_bundle[
            "draft_groups"
        ]

        encoders = self.win_bundle[
            "multi_hot_encoders"
        ]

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

        scaler = self.win_bundle[
            "stat_scaler"
        ]

        scaled_features = scaler.transform(
            feature_data.to_numpy(dtype=float)
        )   

        return csr_matrix(scaled_features)

    def prepare_win_features(self, draft):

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

    def predict_win(self, draft):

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

