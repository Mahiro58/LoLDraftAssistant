from itertools import combinations, product

import numpy as np

class ChampionStatistics:

    def __init__(
        self,
        statistics,
        alpha=20,
        prior=0.5
    ):

        self.statistics = statistics

        self.alpha = alpha

        self.prior = prior

    def smoothed_win_rate(self, wins, games):

        return (

            wins + self.alpha * self.prior

        ) / (

            games + self.alpha

        )

    def get_statistic(self, category, key):

        wins, games = self.statistics[
            category
        ].get(key, (0, 0))

        return {

            "wins": int(wins),

            "games": int(games),

            "win_rate": self.smoothed_win_rate(
                wins,
                games
            )

        }

    def get_champion(self, champion):

        return self.get_statistic(

            "champion",

            champion

        )

    def get_synergy(self, champion_a, champion_b):

        key = tuple(sorted([
            champion_a,
            champion_b
        ]))

        return self.get_statistic(
            "synergy",
            key
        )

    def get_counter(self, champion, opponent):

        return self.get_statistic(

            "counter",

            (champion, opponent)

        )

    def average_statistics(self, records):

        if not records:

            return self.prior, 0.0

        rates = [

            record["win_rate"]

            for record in records

        ]

        counts = [

            record["games"]

            for record in records

        ]

        return (

            float(np.mean(rates)),

            float(np.mean(counts))

        )

    def calculate_champion_features(self, picks):

        records = [

            self.get_champion(champion)

            for champion in picks

        ]

        return self.average_statistics(records)

    def calculate_synergy_features(self, picks):

        records = [

            self.get_synergy(
                champion_a,
                champion_b
            )

            for champion_a, champion_b in combinations(
                sorted(picks),
                2
            )

        ]

        return self.average_statistics(records)

    def calculate_counter_features(
        self,
        blue_picks,
        red_picks
    ):

        records = [

            self.get_counter(
                blue_champion,
                red_champion
            )

            for blue_champion, red_champion in product(
                blue_picks,
                red_picks
            )

        ]

        return self.average_statistics(records)

    def calculate_draft_features(self, draft):

        blue_picks = draft.get_team_picks("blue")

        red_picks = draft.get_team_picks("red")

        blue_wr, blue_wr_count = (
            self.calculate_champion_features(
                blue_picks
            )
        )

        red_wr, red_wr_count = (
            self.calculate_champion_features(
                red_picks
            )
        )

        blue_synergy, blue_synergy_count = (
            self.calculate_synergy_features(
                blue_picks
            )
        )

        red_synergy, red_synergy_count = (
            self.calculate_synergy_features(
                red_picks
            )
        )

        counter_wr, counter_count = (
            self.calculate_counter_features(
                blue_picks,
                red_picks
            )
        )

        return {

            "blue_champion_wr": blue_wr,

            "red_champion_wr": red_wr,

            "champion_wr_diff": blue_wr - red_wr,

            "blue_synergy_wr": blue_synergy,

            "red_synergy_wr": red_synergy,

            "synergy_diff": blue_synergy - red_synergy,

            "blue_counter_wr": counter_wr,

            "blue_champion_samples": blue_wr_count,

            "red_champion_samples": red_wr_count,

            "blue_synergy_samples": blue_synergy_count,

            "red_synergy_samples": red_synergy_count,

            "counter_samples": counter_count

        }

    