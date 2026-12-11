from pathlib import Path
from functools import lru_cache

import json

from PIL import Image, ImageOps, ImageDraw


class ChampionAssets:
    """
    Zarządza lokalnymi zasobami graficznymi bohaterów.

    Odpowiada za:
    - wczytanie manifestu,
    - wyszukiwanie portretów,
    - zmianę rozmiaru obrazów,
    - wyszarzanie ikon,
    - tworzenie ikon zbanowanych bohaterów,
    - tworzenie zastępczych obrazów.

    Nie wymaga połączenia z internetem.
    """

    def __init__(self, assets_dir=None):

        if assets_dir is None:

            assets_dir = (
                Path(__file__)
                .resolve()
                .parent
                .parent
                / "assets"
                / "champions"
            )

        self.assets_dir = Path(assets_dir)

        self.manifest_path = (
            self.assets_dir / "manifest.json"
        )

        self.manifest = self.load_manifest()

        self.champion_mapping = (
            self.manifest.get("champions", {})
        )

        self.data_dragon_version = (
            self.manifest.get("data_dragon_version")
        )

    def load_manifest(self):
        """
        Wczytuje mapowanie nazw bohaterów.

        Jeżeli manifest nie istnieje,
        aplikacja nadal może się uruchomić,
        korzystając z obrazów zastępczych.
        """

        if not self.manifest_path.is_file():

            return {}

        with self.manifest_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def get_icon_path(self, champion):
        """
        Zwraca ścieżkę do portretu bohatera.

        Jeżeli obraz nie istnieje,
        zwraca None.
        """

        filename = self.champion_mapping.get(
            champion
        )

        if filename is None:

            return None

        path = self.assets_dir / filename

        if not path.is_file():

            return None

        return path

    def has_icon(self, champion):
        """Sprawdza dostępność portretu."""

        return self.get_icon_path(
            champion
        ) is not None

    def get_missing_champions(self, champions):
        """Zwraca listę bohaterów bez portretów."""

        return sorted(
            champion
            for champion in champions
            if not self.has_icon(champion)
        )

    def get_asset_info(self):
        """Zwraca podstawowe informacje o zasobach."""

        available_count = sum(
            self.has_icon(champion)
            for champion in self.champion_mapping
        )

        return {
            "version": self.data_dragon_version,

            "registered_champions": len(
                self.champion_mapping
            ),

            "available_icons": available_count
        }

    def create_placeholder(self, size=120):
        """
        Tworzy obraz zastępczy dla pustej pozycji
        lub bohatera bez dostępnego portretu.
        """

        image = Image.new(
            "RGBA",
            (size, size),
            (25, 32, 45, 255)
        )

        draw = ImageDraw.Draw(image)

        margin = max(
            2,
            int(size * 0.06)
        )

        draw.rectangle(
            (
                margin,
                margin,
                size - margin - 1,
                size - margin - 1
            ),

            outline=(65, 80, 105, 255),

            width=max(
                1,
                size // 60
            )
        )

        draw.text(
            (size / 2, size / 2),

            "?",

            fill=(140, 155, 175, 255),

            anchor="mm"
        )

        return image

    @lru_cache(maxsize=2048)
    def _load_icon(self, champion, size):
        """
        Wczytuje i zapamiętuje przeskalowany obraz.

        Cache ogranicza wielokrotne odczyty
        tych samych obrazów z dysku.
        """

        path = self.get_icon_path(
            champion
        )

        if path is None:

            return self.create_placeholder(
                size
            )

        try:

            with Image.open(path) as source:

                image = source.convert("RGBA")

                image = ImageOps.fit(
                    image,

                    (size, size),

                    method=Image.Resampling.LANCZOS
                )

            return image

        except OSError:

            return self.create_placeholder(
                size
            )

    def get_icon(
        self,
        champion,
        size=120,
        grayscale=False,
        banned=False,
        border_color=None
    ):
        """
        Zwraca obraz bohatera gotowy do wyświetlenia.

        Parametry:
            champion:
                Nazwa bohatera.

            size:
                Szerokość i wysokość obrazu.

            grayscale:
                Czy obraz ma być wyszarzony.

            banned:
                Czy obraz reprezentuje bana.

            border_color:
                Opcjonalny kolor obramowania.

        Przykład:
            get_icon(
                "Ahri",
                size=80,
                banned=True
            )
        """

        if size < 1:

            raise ValueError(
                "Rozmiar musi być większy od zera"
            )

        # Pracujemy na kopii obrazu,
        # aby nie modyfikować zasobów w cache.
        image = self._load_icon(
            champion,
            size
        ).copy()

        if grayscale or banned:

            alpha = image.getchannel("A")

            image = ImageOps.grayscale(
                image
            ).convert("RGBA")

            image.putalpha(alpha)

        if banned:

            draw = ImageDraw.Draw(image)

            margin = max(
                1,
                int(size * 0.12)
            )

            # Czerwona linia oznaczająca bana.
            draw.line(
                (
                    margin,
                    size - margin,

                    size - margin,
                    margin
                ),

                fill=(235, 65, 65, 255),

                width=max(2, size // 12)
            )

        if border_color is not None:

            draw = ImageDraw.Draw(image)

            draw.rectangle(
                (
                    0,
                    0,
                    size - 1,
                    size - 1
                ),

                outline=border_color,

                width=max(2, size // 25)
            )

        return image