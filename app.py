import streamlit as st

from src.model_manager import ModelManager
from src.champion_assets import ChampionAssets


# ==================================================
# KONFIGURACJA STRONY
# ==================================================

st.set_page_config(
    page_title="LoL Draft Assistant",
    page_icon="⚔️",
    layout="wide"
)


# ==================================================
# ŁADOWANIE MODELI ORAZ ZASOBÓW
# ==================================================

@st.cache_resource
def load_manager():
    """
    Wczytuje modele ML.

    Cache zapobiega wczytywaniu modeli od nowa
    przy każdej interakcji użytkownika.
    """

    return ModelManager()


@st.cache_resource
def load_assets():
    """Wczytuje lokalne zasoby graficzne."""

    return ChampionAssets()


manager = load_manager()

assets = load_assets()


# ==================================================
# STYLE CSS
# ==================================================

st.markdown(
    """
    <style>

    .block-container {
        max-width: 1800px;
        padding-top: 2rem;
    }

    .main-title {
        text-align: center;
        color: #C8AA6E;
        font-size: 42px;
        font-weight: 800;
        letter-spacing: 3px;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: #8494AA;
        margin-bottom: 35px;
    }

    div[data-testid="stImage"] img {
        border-radius: 6px;
    }

    </style>
    """,

    unsafe_allow_html=True
)


# ==================================================
# NAGŁÓWEK
# ==================================================

st.markdown(
    """
    <div class="main-title">
        LOL DRAFT ASSISTANT
    </div>

    <div class="subtitle">
        Intelligent Machine Learning Draft Assistant
    </div>
    """,

    unsafe_allow_html=True
)


# ==================================================
# INFORMACJE O ZASOBACH
# ==================================================

asset_info = assets.get_asset_info()

column_1, column_2, column_3 = st.columns(3)

column_1.metric(
    "Bohaterowie",
    len(manager.champions)
)

column_2.metric(
    "Dostępne portrety",
    asset_info["available_icons"]
)

column_3.metric(
    "Wersja Data Dragon",
    asset_info["version"] or "Brak"
)

missing = assets.get_missing_champions(
    manager.champions
)

if missing:

    st.warning(
        "Brakujące portrety: "
        + ", ".join(missing)
    )


st.divider()


# ==================================================
# FILTROWANIE BOHATERÓW
# ==================================================

st.subheader("Champion Pool")

search_column, role_column = st.columns(
    [2, 1]
)

with search_column:

    search = st.text_input(
        "Wyszukaj bohatera",

        placeholder="Np. Ahri, Jinx, Wukong..."
    )

with role_column:

    role = st.selectbox(
        "Pozycja",

        options=[
            "ALL",
            "TOP",
            "JNG",
            "MID",
            "ADC",
            "SUP"
        ]
    )


ROLE_MAPPING = {
    "TOP": "top",
    "JNG": "jng",
    "MID": "mid",
    "ADC": "bot",
    "SUP": "sup"
}


filtered_champions = []

for champion in sorted(manager.champions):

    # Filtrowanie po nazwie.
    if search.lower() not in champion.lower():

        continue

    # Filtrowanie po roli.
    if role != "ALL":

        champion_roles = (
            manager.role_engine.get_champion_roles(
                champion
            )
        )

        if ROLE_MAPPING[role] not in champion_roles:

            continue

    filtered_champions.append(champion)


st.caption(
    f"Znaleziono bohaterów: "
    f"{len(filtered_champions)}"
)


# ==================================================
# GALERIA BOHATERÓW
# ==================================================

if "selected_champion" not in st.session_state:

    st.session_state.selected_champion = None


def select_champion(champion):
    """
    Zapisuje wybranego bohatera w stanie sesji.

    Dzięki temu zaznaczenie pozostaje aktywne
    po ponownym wykonaniu skryptu Streamlit.
    """

    st.session_state.selected_champion = champion


CHAMPIONS_PER_ROW = 8

for start in range(
    0,

    len(filtered_champions),

    CHAMPIONS_PER_ROW
):

    columns = st.columns(
        CHAMPIONS_PER_ROW
    )

    row = filtered_champions[
        start:start + CHAMPIONS_PER_ROW
    ]

    for column, champion in zip(
        columns,
        row
    ):

        with column:

            selected = (
                st.session_state.selected_champion
                == champion
            )

            border_color = (
                "#C8AA6E"
                if selected
                else None
            )

            image = assets.get_icon(
                champion,

                size=120,

                border_color=border_color
            )

            st.image(
                image,
                use_container_width=True
            )

            st.button(
                champion,

                key=f"champion_{champion}",

                use_container_width=True,

                on_click=select_champion,

                args=(champion,)
            )


# ==================================================
# WYBRANY BOHATER
# ==================================================

selected = st.session_state.selected_champion

if selected is not None:

    st.divider()

    st.subheader(
        f"Wybrany bohater: {selected}"
    )

    image_column, info_column = st.columns(
        [1, 5]
    )

    with image_column:

        st.image(
            assets.get_icon(
                selected,
                size=160,
                border_color="#C8AA6E"
            )
        )

    with info_column:

        statistic = (
            manager.champion_statistics.get_champion(
                selected
            )
        )

        champion_roles = (
            manager.role_engine.get_champion_roles(
                selected
            )
        )

        st.write(
            "Pozycje:",
            ", ".join(champion_roles).upper()
        )

        metric_1, metric_2, metric_3 = st.columns(3)

        metric_1.metric(
            "Historyczny win rate",
            f"{statistic['win_rate']:.2%}"
        )

        metric_2.metric(
            "Liczba meczów",
            statistic["games"]
        )

        metric_3.metric(
            "Liczba zwycięstw",
            statistic["wins"]
        )


# ==================================================
# INFORMACJA O PROJEKCIE
# ==================================================

st.divider()

st.caption(
    "LoL Draft Assistant — projekt edukacyjny "
    "wykorzystujący uczenie maszynowe. "
    "Portrety bohaterów pochodzą z Riot Data Dragon. "
    "Projekt nie jest oficjalnym produktem Riot Games."
)