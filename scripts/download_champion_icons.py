from pathlib import Path
from io import BytesIO
import json
import re
import sys
import time

import joblib
import requests

from PIL import Image


# Główny katalog projektu.
ROOT_DIR = Path(__file__).resolve().parent.parent

# Katalog, w którym przechowujemy portrety.
ASSETS_DIR = ROOT_DIR / "assets" / "champions"

# Plik modelu zawierający listę naszych bohaterów.
MODEL_PATH = ROOT_DIR / "models" / "win_predictor.joblib"

# Adres Riot Data Dragon.
DATA_DRAGON_URL = "https://ddragon.leagueoflegends.com"

# Plik mapujący nazwy bohaterów na pliki graficzne.
MANIFEST_PATH = ASSETS_DIR / "manifest.json"


def normalize_name(name):
    """
    Normalizuje nazwę bohatera.

    Przykłady:
        Kai'Sa       -> kaisa
        Dr. Mundo    -> drmundo
        Jarvan IV    -> jarvaniv

    Dzięki temu możemy dopasować nazwy
    ze zbioru danych do Riot Data Dragon.
    """

    return re.sub(
        r"[^a-z0-9]",
        "",
        name.lower()
    )


def get_model_champions():
    """
    Pobiera listę bohaterów z zapisanego modelu.

    Nie tworzymy ręcznie listy 173 postaci.
    Wykorzystujemy dokładnie te nazwy,
    których używają nasze modele ML.
    """

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            f"Nie znaleziono modelu: {MODEL_PATH}"
        )

    bundle = joblib.load(MODEL_PATH)

    return sorted(
        set(bundle["champions"])
    )


def get_latest_version(session):
    """
    Pobiera najnowszą dostępną wersję
    zasobów Riot Data Dragon.
    """

    url = f"{DATA_DRAGON_URL}/api/versions.json"

    response = session.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    versions = response.json()

    if not versions:

        raise ValueError(
            "Nie znaleziono dostępnych wersji"
        )

    return versions[0]


def get_champion_data(session, version):
    """
    Pobiera informacje o bohaterach.

    Metadane zawierają między innymi:
    - nazwę wyświetlaną w grze,
    - identyfikator bohatera,
    - nazwę pliku graficznego.
    """

    url = (
        f"{DATA_DRAGON_URL}/cdn/{version}"
        "/data/en_US/champion.json"
    )

    response = session.get(
        url,
        timeout=30
    )

    response.raise_for_status()

    return response.json()["data"]


def build_champion_mapping(champion_data):
    """
    Buduje mapowanie znormalizowanych nazw
    oraz identyfikatorów Riot na metadane.
    """

    mapping = {}

    for champion in champion_data.values():

        aliases = [
            champion["name"],
            champion["id"]
        ]

        for alias in aliases:

            mapping[
                normalize_name(alias)
            ] = champion

    # Specjalne przypadki, w których nazwa
    # bohatera różni się od identyfikatora Riot.
    special_aliases = {
        "MonkeyKing": "Wukong",
        "Nunu": "Nunu & Willump",
        "Renata": "Renata Glasc"
    }

    for alias, name in special_aliases.items():

        normalized_name = normalize_name(name)

        if normalized_name in mapping:

            mapping[
                normalize_name(alias)
            ] = mapping[normalized_name]

    return mapping


def download_image(
    session,
    version,
    champion,
    destination,
    attempts=3
):
    """
    Pobiera ikonę bohatera.

    Sprawdzamy, czy pobrane dane rzeczywiście
    reprezentują poprawny obraz.

    W przypadku chwilowych problemów sieciowych
    ponawiamy próbę pobrania.
    """

    image_name = champion["image"]["full"]

    url = (
        f"{DATA_DRAGON_URL}/cdn/{version}"
        f"/img/champion/{image_name}"
    )

    for attempt in range(attempts):

        try:

            response = session.get(
                url,
                timeout=30
            )

            response.raise_for_status()

            # Weryfikujemy i zapisujemy poprawny obraz PNG.
            with Image.open(
                BytesIO(response.content)
            ) as image:

                image.load()

                image.convert("RGBA").save(
                    destination,
                    format="PNG"
                )

            return

        except (
            requests.RequestException,
            OSError
        ):

            if attempt == attempts - 1:

                raise

            time.sleep(2 ** attempt)


def download_champion_icons():
    """
    Główna funkcja skryptu.

    Pobiera portrety wszystkich bohaterów
    wykorzystywanych przez nasze modele.
    """

    ASSETS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    champions = get_model_champions()

    print(
        f"Liczba bohaterów w modelu: "
        f"{len(champions)}"
    )

    downloaded = 0

    skipped = 0

    missing = []

    failed = []

    manifest = {}

    with requests.Session() as session:

        version = get_latest_version(session)

        print(
            f"Wersja Data Dragon: {version}"
        )

        champion_data = get_champion_data(
            session,
            version
        )

        champion_mapping = build_champion_mapping(
            champion_data
        )

        print(
            f"Liczba bohaterów w Data Dragon: "
            f"{len(champion_data)}"
        )

        print("\nPobieranie portretów...\n")

        for index, name in enumerate(
            champions,
            start=1
        ):

            normalized = normalize_name(name)

            champion = champion_mapping.get(
                normalized
            )

            if champion is None:

                missing.append(name)

                print(
                    f"[{index}/{len(champions)}] "
                    f"BRAK DOPASOWANIA: {name}"
                )

                continue

            # Używamy oryginalnego identyfikatora Riot
            # jako bezpiecznej nazwy pliku.
            filename = (
                f"{champion['id']}.png"
            )

            destination = (
                ASSETS_DIR / filename
            )

            # Nie pobieramy ponownie poprawnych plików.
            if destination.is_file():

                try:

                    with Image.open(destination) as image:

                        image.verify()

                    skipped += 1

                    manifest[name] = filename

                    print(
                        f"[{index}/{len(champions)}] "
                        f"ISTNIEJE: {name}"
                    )

                    continue

                except OSError:

                    # Uszkodzony obraz zostanie
                    # zastąpiony poprawnym plikiem.
                    pass

            try:

                download_image(
                    session,
                    version,
                    champion,
                    destination
                )

                manifest[name] = filename

                downloaded += 1

                print(
                    f"[{index}/{len(champions)}] "
                    f"OK: {name}"
                )

            except (
                requests.RequestException,
                OSError
            ) as error:

                failed.append(name)

                print(
                    f"[{index}/{len(champions)}] "
                    f"BŁĄD: {name}: {error}"
                )

    # Zapisujemy mapowanie nazw z modelu
    # na rzeczywiste pliki graficzne.
    with MANIFEST_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "data_dragon_version": version,
                "champions": manifest
            },
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 50)

    print("PODSUMOWANIE")

    print("=" * 50)

    print(f"Pobrane portrety: {downloaded}")

    print(f"Istniejące portrety: {skipped}")

    print(f"Brak dopasowania: {len(missing)}")

    print(f"Błędy pobierania: {len(failed)}")

    print(
        f"Łącznie dostępne portrety: "
        f"{len(manifest)}/{len(champions)}"
    )

    if missing:

        print("\nBrakujące dopasowania:")

        for name in missing:

            print(f" - {name}")

    if failed:

        print("\nNieudane pobrania:")

        for name in failed:

            print(f" - {name}")

    print(f"\nManifest: {MANIFEST_PATH}")

    if missing or failed:

        return False

    return True


if __name__ == "__main__":

    success = download_champion_icons()

    sys.exit(0 if success else 1)