from html import escape

import streamlit as st
import pandas as pd

from src.model_manager import ModelManager
from src.draft_assistant import DraftAssistant
from src.champion_assets import ChampionAssets
from src.draft_state import POSITIONS


# ==================================================
# KONFIGURACJA APLIKACJI
# ==================================================

st.set_page_config(
    page_title="LoL Draft Assistant",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# STAŁE
# ==================================================

BLUE_COLOR = "#3995F9"

RED_COLOR = "#EF5350"

GOLD_COLOR = "#C8AA6E"

GREEN_COLOR = "#4ADE80"

ROLE_NAMES = {
    "top": "TOP",
    "jng": "JNG",
    "mid": "MID",
    "bot": "ADC",
    "sup": "SUP"
}

ROLE_FILTERS = {
    "ALL": None,
    "TOP": "top",
    "JNG": "jng",
    "MID": "mid",
    "ADC": "bot",
    "SUP": "sup"
}

COMPONENT_NAMES = {
    "intent": "Intencja przeciwnika",
    "picked_threat": "Zagrożenie dla picków",
    "planned_threat": "Zagrożenie dla planu",
    "enemy_synergy": "Synergia przeciwnika",
    "champion_strength": "Skuteczność bohatera",
    "win_prediction": "Win Predictor"
}


# ==================================================
# ŁADOWANIE MODELI I ZASOBÓW
# ==================================================

@st.cache_resource
def load_manager():
    """
    Ładuje modele ML tylko raz.

    Dzięki temu nie musimy ponownie odczytywać
    plików joblib przy każdym kliknięciu.
    """

    return ModelManager()


@st.cache_resource
def load_assets():
    """Ładuje manifest i zasoby graficzne."""

    return ChampionAssets()


manager = load_manager()

assets = load_assets()


# ==================================================
# STAN SESJI
# ==================================================

def initialize_session():
    """
    Inicjalizuje stan aplikacji.

    DraftAssistant przechowujemy w session_state,
    ponieważ jego stan zmienia się podczas draftu.
    """

    if "assistant" not in st.session_state:

        st.session_state.assistant = DraftAssistant(
            manager=manager,
            own_side="blue",
            blue_first_pick=True
        )

    defaults = {
        "selected_champion": None,

        "recommendations": None,

        "opponent_predictions": None,

        "plan_evaluation": None,

        "comparison_result": None,

        "ban_evaluation": None,

        "draft_message": None,

        "draft_message_type": "success",

        "widget_revision": 0
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


initialize_session()

assistant = st.session_state.assistant


# ==================================================
# STYLE CSS
# ==================================================

st.html(
    """
    <style>

    /* =============================================
       GŁÓWNY UKŁAD
       ============================================= */

    .block-container {
        max-width: 1800px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    /* =============================================
       NAGŁÓWEK
       ============================================= */

    .main-title {
        text-align: center;
        font-size: 32px;
        font-weight: 800;
        color: #C8AA6E;
        letter-spacing: 3px;
        margin-bottom: 4px;
    }

    .main-subtitle {
        text-align: center;
        color: #8494AA;
        margin-bottom: 15px;
        font-size: 11px;
    }

    /* =============================================
       NAGŁÓWKI DRUŻYN
       ============================================= */

    .team-title {
        text-align: center;
        font-size: 17px;
        font-weight: 800;
        padding: 8px;
        border-radius: 6px;
        margin-bottom: 5px;
        letter-spacing: 2px;
    }

    .blue-title {
        color: #63ACFF;
        background: #14283F;
        border: 1px solid #3995F9;
    }

    .red-title {
        color: #FF7979;
        background: #381D25;
        border: 1px solid #EF5350;
    }

    /* =============================================
       AKTUALNY RUCH
       ============================================= */

    .turn-indicator {
        text-align: center;
        padding: 10px;
        margin-bottom: 5px;
        border-radius: 6px;
        background-color: #151E2B;
        font-size: 14px;
        font-weight: 700;
        line-height: 1.5;
    }

    /* =============================================
       PASEK PRAWDOPODOBIEŃSTWA
       ============================================= */

    .win-bar {
        display: flex;
        overflow: hidden;
        width: 100%;
        height: 30px;
        border-radius: 6px;
        background: #1F2937;
        margin-bottom: 4px;
    }

    .win-blue {
        background: linear-gradient(
            90deg,
            #174F91,
            #3995F9
        );

        display: flex;
        align-items: center;
        justify-content: flex-start;
        padding-left: 10px;
        font-size: 13px;
        font-weight: bold;
        color: white;
        box-sizing: border-box;
    }

    .win-red {
        background: linear-gradient(
            90deg,
            #EF5350,
            #912B37
        );

        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 10px;
        font-size: 13px;
        font-weight: bold;
        color: white;
        box-sizing: border-box;
    }

    /* =============================================
       PORTRETY BOHATERÓW
       ============================================= */

    div[data-testid="stImage"] img {
        border-radius: 4px;
    }

    /* =============================================
       PRZEWIJANY CHAMPION POOL

       Klasa jest powiązana z kluczem kontenera:
       champion_pool_scroll.

       Dzięki temu nie zmieniamy przycisków
       w pozostałych częściach aplikacji.
       ============================================= */

    .st-key-champion_pool_scroll
    div[data-testid="stVerticalBlock"] {
        gap: 0.3rem;
    }

    .st-key-champion_pool_scroll
    div[data-testid="stButton"] button {
        min-height: 27px;
        padding: 3px 2px;
        font-size: 10px;
        line-height: 1.15;
        border-radius: 3px;
    }

    .st-key-champion_pool_scroll
    div[data-testid="stButton"] p {
        font-size: 10px;
        overflow-wrap: anywhere;
    }

    .st-key-champion_pool_scroll
    div[data-testid="stImage"] {
        margin: 0 auto;
    }

    /* =============================================
       POZOSTAŁE PRZYCISKI
       ============================================= */

    div[data-testid="stButton"] button {
        border-radius: 5px;
    }

    /* =============================================
       PASEK PRZEWIJANIA
       ============================================= */

    ::-webkit-scrollbar {
        width: 8px;
    }

    ::-webkit-scrollbar-track {
        background: #0B1018;
    }

    ::-webkit-scrollbar-thumb {
        background: #39485D;
        border-radius: 5px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: #C8AA6E;
    }

    </style>
    """
)


# ==================================================
# FUNKCJE POMOCNICZE
# ==================================================

def invalidate_analysis():
    """
    Usuwa wyniki obliczone dla poprzedniego draftu.

    Wywołujemy tę funkcję po zmianie picku, bana,
    własnego planu lub pozycji przeciwnika.
    """

    keys = [
        "recommendations",
        "opponent_predictions",
        "plan_evaluation",
        "comparison_result",
        "ban_evaluation"
    ]

    for key in keys:

        st.session_state[key] = None


def show_message(message, message_type="success"):
    """Zapisuje komunikat do wyświetlenia po zmianie."""

    st.session_state.draft_message = message

    st.session_state.draft_message_type = message_type


def select_champion(champion):
    """Zaznacza bohatera w galerii."""

    st.session_state.selected_champion = champion


def apply_selected_champion():
    """
    Zatwierdza zaznaczoną postać jako aktualny pick
    lub ban, zgodnie z kolejnością draftu.
    """

    champion = st.session_state.selected_champion

    if champion is None:

        show_message(
            "Najpierw wybierz bohatera.",
            "warning"
        )

        return

    try:

        event = assistant.apply_action(champion)

        action_name = event["action"].upper()

        side_name = event["side"].upper()

        show_message(
            f"{side_name} – {action_name}: {champion}"
        )

        st.session_state.selected_champion = None

        invalidate_analysis()

    except ValueError as error:

        show_message(
            str(error),
            "error"
        )


def undo_action():
    """Cofa ostatnią decyzję draftu."""

    action = assistant.undo_action()

    if action is None:

        return

    invalidate_analysis()

    st.session_state.selected_champion = None

    # Zmieniamy klucze widżetów pozycji po cofnięciu,
    # aby odzwierciedlały rzeczywisty stan draftu.
    st.session_state.widget_revision += 1

    show_message(
        f"Cofnięto: {action['champion']}"
    )


def reset_draft(
    own_side,
    blue_first_pick,
    keep_plan
):
    """Rozpoczyna nowy draft."""

    assistant.reset(
        own_side=own_side,
        blue_first_pick=blue_first_pick,
        keep_plan=keep_plan
    )

    invalidate_analysis()

    st.session_state.selected_champion = None

    st.session_state.widget_revision += 1

    show_message(
        "Rozpoczęto nowy draft."
    )


def role_label(position):
    """Zamienia wewnętrzny kod pozycji na nazwę."""

    return ROLE_NAMES.get(
        position,
        position.upper()
    )


def format_probability(value):
    """Formatuje prawdopodobieństwo jako procent."""

    if value is None:

        return "Brak danych"

    return f"{value:.2%}"


def format_difference(value):
    """Formatuje różnicę w punktach procentowych."""

    if value is None:

        return "Brak danych"

    return f"{value:+.2f} p.p."


# ==================================================
# PANEL BOCZNY
# ==================================================

def render_sidebar():
    """
    Wyświetla konfigurację oraz podstawowe
    informacje o projekcie.
    """

    with st.sidebar:

        st.header("Konfiguracja draftu")

        own_side = st.radio(
            "Nasza drużyna",

            options=["blue", "red"],

            index=(
                0
                if assistant.own_side == "blue"
                else 1
            ),

            format_func=lambda side: (
                side.upper() + " TEAM"
            )
        )

        first_pick = st.radio(
            "Pierwszy pick",

            options=["blue", "red"],

            index=(
                0
                if assistant.draft.blue_first_pick
                else 1
            ),

            format_func=str.upper
        )

        keep_plan = st.checkbox(
            "Zachowaj plan po resecie",

            value=True
        )

        st.button(
            "Rozpocznij nowy draft",

            type="primary",

            width="stretch",

            on_click=reset_draft,

            args=(
                own_side,
                first_pick == "blue",
                keep_plan
            )
        )

        if own_side != assistant.own_side:

            st.caption(
                "Zmiana strony zacznie obowiązywać "
                "po rozpoczęciu nowego draftu."
            )

        st.divider()

        st.header("Zasoby")

        asset_info = assets.get_asset_info()

        st.write(
            "Bohaterowie:",
            len(assistant.get_champions())
        )

        st.write(
            "Portrety:",
            asset_info["available_icons"]
        )

        st.write(
            "Data Dragon:",

            asset_info["version"] or "Brak"
        )

        st.divider()

        with st.expander("Informacje o modelach"):

            st.json(
                assistant.get_model_info()
            )

        st.caption(
            "Projekt zaliczeniowy – Systemy "
            "Sztucznej Inteligencji."
        )


# ==================================================
# NAGŁÓWEK
# ==================================================

def render_header():
    """Wyświetla kompaktowy nagłówek aplikacji."""

    st.html(
        """
        <div class="main-title">
            LOL DRAFT ASSISTANT
        </div>
        <div class="main-subtitle">
            COMPOSITION ANALYSIS • MACHINE LEARNING • DRAFT RECOMMENDATIONS
        </div>
        """
    )


# ==================================================
# ESTYMACJA ZWYCIĘSTWA
# ==================================================

def render_win_estimation():
    """
    Wyświetla pasek eksperymentalnej estymacji
    zwycięstwa obu drużyn.
    """

    probabilities = assistant.predict_win()

    blue = probabilities["blue"] * 100

    red = probabilities["red"] * 100

    st.html(
        f"""
        <div class="win-bar">
            <div class="win-blue"
                 style="width: {blue:.4f}%;">
                BLUE {blue:.1f}%
            </div>
            <div class="win-red"
                 style="width: {red:.4f}%;">
                {red:.1f}% RED
            </div>
        </div>
        """
    )

    st.caption(
        "Eksperymentalna estymacja modelu. "
        "Test ROC AUC: 0,504. "
        "Wynik ma charakter pomocniczy."
    )


# ==================================================
# AKTUALNY RUCH
# ==================================================

def render_current_turn():
    """
    Wyświetla aktualny ruch oraz postęp draftu
    w jednym kompaktowym panelu.
    """

    action = assistant.get_next_action()

    if action is None:

        st.success(
            "Draft zakończony — 20/20"
        )

        return

    side = action["side"]

    color = (
        BLUE_COLOR
        if side == "blue"
        else RED_COLOR
    )

    team_name = (
        "NASZA DRUŻYNA"
        if assistant.is_own_turn()
        else "PRZECIWNIK"
    )

    action_name = action["action"].upper()

    st.html(
        f"""
        <div class="turn-indicator"
             style="border: 1px solid {color};">

            <span style="color: {color};">
                {side.upper()} TEAM
            </span>

            &nbsp; | &nbsp;

            {action_name} {action["number"]}

            &nbsp; | &nbsp;

            {team_name}

            &nbsp; | &nbsp;

            KROK {action["step"]}/20

        </div>
        """
    )

    st.progress(
        assistant.draft.current_step / 20
    )


# ==================================================
# PANEL DRUŻYNY
# ==================================================

def render_team(side):
    """
    Wyświetla kompaktowy panel drużyny.

    Sloty picków przedstawiają kolejność wybierania
    bohaterów, a nie ich ostateczne pozycje.
    """

    color = (
        BLUE_COLOR
        if side == "blue"
        else RED_COLOR
    )

    title_class = (
        "blue-title"
        if side == "blue"
        else "red-title"
    )

    picks = assistant.draft.get_team_picks(side)

    bans = assistant.draft.get_team_bans(side)

    # ==============================================
    # NAGŁÓWEK DRUŻYNY
    # ==============================================

    st.html(
        f"""
        <div class="team-title {title_class}">
            {side.upper()} TEAM
        </div>
        """
    )

    st.caption(
        "Nasza drużyna"

        if side == assistant.own_side

        else "Drużyna przeciwnika"
    )

    # ==============================================
    # PICKI
    # ==============================================

    st.markdown("#### Picki")

    for index in range(5):

        champion = (
            picks[index]

            if index < len(picks)

            else None
        )

        image_column, info_column = st.columns(
            [1, 2],

            gap="small"
        )

        with image_column:

            st.image(
                assets.get_icon(
                    champion,

                    size=96,

                    border_color=(
                        color

                        if champion is not None

                        else None
                    )
                ),

                width=64
            )

        with info_column:

            if champion is not None:

                st.markdown(
                    f"**{champion}**"
                )

                roles = (
                    manager.role_engine.get_champion_roles(
                        champion
                    )
                )

                st.caption(
                    " / ".join(
                        role_label(role)

                        for role in roles
                    )
                )

            else:

                st.caption(
                    f"PICK {index + 1}"
                )

                st.caption(
                    "Oczekiwanie..."
                )

    # ==============================================
    # BANY
    # ==============================================

    st.markdown("#### Bany")

    ban_columns = st.columns(
        5,

        gap="small"
    )

    for index, column in enumerate(
        ban_columns
    ):

        champion = (
            bans[index]

            if index < len(bans)

            else None
        )

        with column:

            st.image(
                assets.get_icon(
                    champion,

                    size=80,

                    banned=(
                        champion is not None
                    )
                ),

                width=40
            )

            if champion is not None:

                st.caption(champion)

            else:

                st.caption(
                    f"B{index + 1}"
                )

    st.caption(
        f"Picki: {len(picks)}/5 "
        f"| Bany: {len(bans)}/5"
    )


# ==================================================
# FILTROWANIE CHAMPION POOL
# ==================================================

def filter_champions(
    search,
    role,
    hide_unavailable
):
    """
    Filtruje bohaterów po nazwie, pozycji
    oraz aktualnej dostępności.
    """

    unavailable = (
        assistant.get_unavailable_champions()
    )

    position = ROLE_FILTERS[role]

    result = []

    for champion in assistant.get_champions():

        if search.lower() not in champion.lower():

            continue

        if (
            hide_unavailable

            and champion in unavailable
        ):

            continue

        if position is not None:

            roles = (
                manager.role_engine.get_champion_roles(
                    champion
                )
            )

            if position not in roles:

                continue

        result.append(champion)

    return result


# ==================================================
# GALERIA BOHATERÓW
# ==================================================

def render_champion_pool():
    """
    Wyświetla kompaktową, przewijaną galerię bohaterów.

    Funkcjonalności:
    - wyszukiwanie po nazwie,
    - filtrowanie pozycji przyciskami,
    - filtrowanie dostępności,
    - przewijanie zamiast stronicowania,
    - oznaczanie planowanych bohaterów,
    - oznaczanie rekomendowanych bohaterów,
    - wyszarzanie niedostępnych postaci,
    - przekreślanie zbanowanych postaci.
    """

    st.subheader("Champion Pool")

    # ==============================================
    # WYSZUKIWARKA
    # ==============================================

    search_column, available_column = st.columns(
        [3, 1]
    )

    with search_column:

        search = st.text_input(
            "Wyszukaj bohatera",

            placeholder="Wyszukaj bohatera...",

            key="champion_search",

            label_visibility="collapsed"
        )

    with available_column:

        hide_unavailable = st.checkbox(
            "Tylko dostępni",

            value=False,

            key="hide_unavailable_champions"
        )

    # ==============================================
    # FILTROWANIE POZYCJI
    # ==============================================

    role = st.radio(
        "Pozycja",

        options=list(ROLE_FILTERS),

        horizontal=True,

        label_visibility="collapsed",

        key="champion_role_radio"
    )

    # Pobieramy bohaterów spełniających filtry.
    champions = filter_champions(
        search,

        role,

        hide_unavailable
    )

    # ==============================================
    # INFORMACJE O BOHATERACH
    # ==============================================

    unavailable = set(
        assistant.get_unavailable_champions()
    )

    banned = set(
        assistant.draft.get_team_bans("blue")

        + assistant.draft.get_team_bans("red")
    )

    planned = set(
        assistant.plan.get_planned_champions()
    )

    recommendations = (
        st.session_state.recommendations or []
    )

    recommended = {
        item["champion"]

        for item in recommendations
    }

    selected = st.session_state.selected_champion

    st.caption(
        f"Wyświetlani: {len(champions)} "
        f"| Dostępni: "
        f"{len(assistant.get_available_champions())}"
    )

    # ==============================================
    # PRZEWIJANY PANEL
    # ==============================================

    champions_per_row = 8

    icon_size = 64

    with st.container(
        height=430,

        border=True,

        key="champion_pool_scroll"
    ):

        if not champions:

            st.info(
                "Nie znaleziono bohaterów."
            )

        for start in range(
            0,

            len(champions),

            champions_per_row
        ):

            columns = st.columns(
                champions_per_row,

                gap="small"
            )

            row = champions[
                start:start + champions_per_row
            ]

            for column, champion in zip(
                columns,

                row
            ):

                with column:

                    # ==============================
                    # OBRAMOWANIE PORTRETU
                    # ==============================

                    border_color = None

                    if champion in recommended:

                        border_color = GREEN_COLOR

                    if champion in planned:

                        border_color = GOLD_COLOR

                    if champion == selected:

                        border_color = "#FFFFFF"

                    # ==============================
                    # PORTRET BOHATERA
                    # ==============================

                    image = assets.get_icon(
                        champion,

                        size=96,

                        grayscale=(
                            champion in unavailable
                        ),

                        banned=champion in banned,

                        border_color=border_color
                    )

                    st.image(
                        image,

                        width=icon_size
                    )

                    # ==============================
                    # WYBÓR BOHATERA
                    # ==============================

                    st.button(
                        champion,

                        key=f"pool_{champion}",

                        width="stretch",

                        disabled=(
                            champion in unavailable

                            or assistant.is_finished()
                        ),

                        on_click=select_champion,

                        args=(champion,)
                    )

    # ==============================================
    # ZATWIERDZANIE WYBORU
    # ==============================================

    render_selected_champion()


# ==================================================
# ZAZNACZONY BOHATER
# ==================================================

def render_selected_champion():
    """
    Wyświetla informacje o zaznaczonej postaci
    oraz przyciski zarządzania draftem.
    """

    selected = st.session_state.selected_champion

    action = assistant.get_next_action()

    if selected is not None:

        image_column, info_column = st.columns(
            [1, 3]
        )

        with image_column:

            st.image(
                assets.get_icon(
                    selected,

                    size=120,

                    border_color=GOLD_COLOR
                ),

                width=100
            )

        with info_column:

            st.markdown(
                f"### {selected}"
            )

            statistics = (
                manager.champion_statistics.get_champion(
                    selected
                )
            )

            roles = (
                manager.role_engine.get_champion_roles(
                    selected
                )
            )

            st.write(
                "Pozycje:",

                ", ".join(
                    role_label(role)
                    for role in roles
                )
            )

            st.write(
                "Historyczny WR:",

                format_probability(
                    statistics["win_rate"]
                )
            )

            st.caption(
                f"Obserwacje: "
                f"{statistics['games']}"
            )

    else:

        st.caption(
            "Wybierz bohatera z galerii."
        )

    confirm_column, undo_column = st.columns(
        [2, 1]
    )

    with confirm_column:

        button_label = (
            f"Zatwierdź {action['action'].upper()}"

            if action is not None

            else "Draft zakończony"
        )

        st.button(
            button_label,

            type="primary",

            width="stretch",

            disabled=(
                selected is None

                or assistant.is_finished()

                or selected in
                assistant.get_unavailable_champions()
            ),

            on_click=apply_selected_champion
        )

    with undo_column:

        st.button(
            "Cofnij",

            width="stretch",

            disabled=(
                assistant.draft.current_step == 0
            ),

            on_click=undo_action
        )

    # Wyświetlanie komunikatów o wykonanym ruchu.
    message = st.session_state.draft_message

    if message:

        message_type = (
            st.session_state.draft_message_type
        )

        if message_type == "error":

            st.error(message)

        elif message_type == "warning":

            st.warning(message)

        else:

            st.success(message)

        st.session_state.draft_message = None


# ==================================================
# PLANOWANIE WŁASNEJ KOMPOZYCJI
# ==================================================

def render_draft_plan():
    """
    Pozwala zaplanować bohaterów dla pięciu pozycji.

    Używamy formularza, aby aktualizacja wszystkich
    preferencji została wykonana jednocześnie.
    """

    st.subheader("Planowana kompozycja")

    st.caption(
        "Zaplanuj bohaterów przed rozpoczęciem draftu. "
        "Ban Engine wykorzysta te preferencje podczas "
        "rekomendowania pierwszych banów."
    )

    current_plan = assistant.get_plan()

    columns = st.columns(5)

    for position, column in zip(
        POSITIONS,
        columns
    ):

        champion = current_plan[position]

        with column:

            st.markdown(
                f"**{role_label(position)}**"
            )

            st.image(
                assets.get_icon(
                    champion,

                    size=120,

                    border_color=(
                        GOLD_COLOR
                        if champion is not None
                        else None
                    )
                ),

                width=100
            )

            st.caption(
                champion or "Brak preferencji"
            )

            if champion is not None:

                status = (
                    assistant.plan.get_champion_status(
                        assistant.draft,

                        position
                    )
                )

                st.caption(
                    f"Status: {status}"
                )

    revision = st.session_state.widget_revision

    with st.form(
        key=f"draft_plan_form_{revision}"
    ):

        selections = {}

        locks = {}

        columns = st.columns(5)

        for position, column in zip(
            POSITIONS,
            columns
        ):

            with column:

                # Pobieramy bohaterów pasujących
                # do określonej pozycji.
                options = [None] + sorted(
                    manager.role_engine.get_champions_for_role(
                        position
                    )
                )

                current = current_plan[position]

                index = (
                    options.index(current)

                    if current in options

                    else 0
                )

                selections[position] = st.selectbox(
                    role_label(position),

                    options=options,

                    index=index,

                    format_func=lambda champion: (
                        champion

                        if champion is not None

                        else "Brak preferencji"
                    ),

                    key=f"plan_{position}_{revision}"
                )

                locks[position] = st.checkbox(
                    "Zablokuj",

                    value=assistant.plan.is_locked(
                        position
                    ),

                    key=f"lock_{position}_{revision}"
                )

        save_clicked = st.form_submit_button(
            "Zapisz plan",

            type="primary",

            width="stretch"
        )

    if save_clicked:

        try:

            # Najpierw przygotowujemy kopię.
            #
            # Dzięki temu niepoprawny plan nie
            # modyfikuje aktualnych preferencji.
            new_plan = assistant.plan.clone()

            new_plan.clear()

            for position in POSITIONS:

                champion = selections[position]

                if champion is None:

                    if locks[position]:

                        raise ValueError(
                            "Nie można zablokować "
                            "pustej pozycji."
                        )

                    continue

                new_plan.set_champion(
                    position=position,

                    champion=champion,

                    locked=locks[position]
                )

            if not new_plan.is_valid():

                raise ValueError(
                    "Niepoprawna kompozycja."
                )

            # Zmieniamy plan dopiero po walidacji.
            assistant.plan = new_plan

            invalidate_analysis()

            st.rerun()

        except ValueError as error:

            st.error(str(error))

    if not assistant.is_plan_compatible():

        st.warning(
            "Plan jest niezgodny z aktualnym draftem. "
            "Sprawdź, czy planowane postacie są nadal "
            "dostępne i czy nie występują konflikty pozycji."
        )

    else:

        st.success(
            "Plan jest zgodny z aktualnym draftem."
        )

    if st.button("Wyczyść plan"):

        assistant.clear_plan()

        invalidate_analysis()

        st.session_state.widget_revision += 1

        st.rerun()


# ==================================================
# REKOMENDACJE PICKÓW I BANÓW
# ==================================================

def render_recommendations():
    """
    Wyświetla ranking decyzji strategicznych.

    Wynik 0-100 jest oceną rekomendacji,
    a nie prawdopodobieństwem zwycięstwa.
    """

    st.subheader("Rekomendacje")

    action = assistant.get_next_action()

    if action is None:

        st.info(
            "Draft został zakończony."
        )

        return

    if not assistant.is_own_turn():

        st.info(
            "Aktualnie ruch należy do przeciwnika. "
            "Przejdź do zakładki Intencje przeciwnika."
        )

        return

    action_name = action["action"]

    position = None

    if action_name == "pick":

        position = st.selectbox(
            "Pozycja rekomendowanego picku",

            options=[None] + list(POSITIONS),

            format_func=lambda value: (
                role_label(value)

                if value is not None

                else "Dowolna pozycja"
            ),

            key="recommended_pick_position"
        )

    if st.button(
        f"Oblicz rekomendacje {action_name.upper()}",

        type="primary",

        width="stretch"
    ):

        st.session_state.recommendations = None

        try:

            with st.spinner(
                "Analizowanie możliwych decyzji..."
            ):

                recommendations = (
                    assistant.recommend_next_action(
                        top_k=10,

                        position=position
                    )
                )

                st.session_state.recommendations = (
                    recommendations
                )

        except ValueError as error:

            st.error(str(error))

    recommendations = (
        st.session_state.recommendations
    )

    if recommendations is None:

        st.caption(
            "Naciśnij przycisk, aby obliczyć ranking."
        )

        return

    if not recommendations:

        st.warning(
            "Nie znaleziono poprawnych rekomendacji."
        )

        return

    st.caption(
        "Ocena strategiczna w skali 0–100. "
        "Nie jest to procent szans na wygraną."
    )

    for rank, item in enumerate(
        recommendations,

        start=1
    ):

        champion = item["champion"]

        score = float(
            item["score"]
        )

        image_column, info_column, score_column = (
            st.columns([1, 5, 2])
        )

        with image_column:

            st.image(
                assets.get_icon(
                    champion,

                    size=100,

                    border_color=GREEN_COLOR
                ),

                width=80
            )

        with info_column:

            st.markdown(
                f"**#{rank} – {champion}**"
            )

            for reason in item.get(
                "reasons",
                []
            ):

                st.caption(reason)

            for warning in item.get(
                "warnings",
                []
            ):

                st.warning(warning)

        with score_column:

            st.metric(
                "Ocena",

                f"{score:.1f}/100"
            )

            st.progress(
                max(
                    0.0,

                    min(
                        1.0,
                        score / 100
                    )
                )
            )

            st.button(
                "Wybierz",

                key=f"recommendation_{rank}_{champion}",

                width="stretch",

                on_click=select_champion,

                args=(champion,)
            )

        with st.expander(
            f"Szczegóły – {champion}"
        ):

            components = item.get(
                "components",
                {}
            )

            weights = item.get(
                "weights",
                {}
            )

            rows = []

            for name, value in components.items():

                if not isinstance(
                    value,
                    (int, float)
                ):

                    continue

                rows.append({
                    "Czynnik": COMPONENT_NAMES.get(
                        name,
                        name
                    ),

                    "Ocena": round(
                        value * 100,
                        2
                    ),

                    "Waga": (
                        f"{weights[name]:.0%}"

                        if name in weights

                        else "—"
                    )
                })

            if rows:

                st.dataframe(
                    pd.DataFrame(rows),

                    hide_index=True,

                    width="stretch"
                )

            win_impact = item.get(
                "win_impact",
                {}
            )

            if (
                isinstance(win_impact, dict)

                and "difference_pp" in win_impact
            ):

                st.write(
                    "Zmiana estymacji Win Predictora:",

                    format_difference(
                        win_impact["difference_pp"]
                    )
                )

        st.divider()


# ==================================================
# INTENCJE PRZECIWNIKA
# ==================================================

def render_opponent_predictions():
    """
    Wyświetla przewidywane przyszłe picki
    przeciwnika na poszczególnych pozycjach.
    """

    st.subheader("Przewidywana kompozycja przeciwnika")

    if assistant.is_finished():

        st.info(
            "Kompozycja przeciwnika jest już znana."
        )

        return

    if st.button(
        "Przewiduj picki przeciwnika",

        type="primary",

        width="stretch"
    ):

        st.session_state.opponent_predictions = None

        try:

            with st.spinner(
                "Analizowanie intencji przeciwnika..."
            ):

                st.session_state.opponent_predictions = (
                    assistant.predict_opponent(
                        top_k=5
                    )
                )

        except ValueError as error:

            st.error(str(error))

    result = (
        st.session_state.opponent_predictions
    )

    if result is None:

        st.caption(
            "Predykcje uwzględniają dotychczasowe "
            "picks, bany oraz dostępne pozycje."
        )

        return

    if not result["valid"]:

        st.warning(
            "Nie udało się rozpoznać poprawnej "
            "kompozycji przeciwnika."
        )

        return

    predictions = result["predictions"]

    if not predictions:

        st.info(
            "Brak pozycji wymagających predykcji."
        )

        return

    st.caption(
        "Prawdopodobieństwa dotyczą osobno każdej "
        "pozycji. Nie są prawdopodobieństwami "
        "wystąpienia całej kompozycji."
    )

    columns = st.columns(5)

    for position, column in zip(
        POSITIONS,
        columns
    ):

        with column:

            st.markdown(
                f"### {role_label(position)}"
            )

            if position not in predictions:

                st.caption(
                    "Pozycja obsadzona"
                )

                continue

            for item in predictions[position]:

                champion = item["champion"]

                probability = item["probability"]

                st.image(
                    assets.get_icon(
                        champion,
                        size=100
                    ),

                    width=65
                )

                st.markdown(
                    f"**{champion}**"
                )

                st.progress(
                    float(probability)
                )

                st.caption(
                    format_probability(
                        probability
                    )
                )


# ==================================================
# RĘCZNE PRZYPISANIA POZYCJI PRZECIWNIKA
# ==================================================

def render_opponent_roles():
    """
    Pozwala użytkownikowi rozstrzygnąć flex picki.

    Przykład:
        Varus może być TOP lub ADC.

    Jeżeli wiemy, że Varus gra ADC, przypisujemy
    mu pozycję bot.
    """

    st.subheader("Pozycje przeciwnika")

    enemy_side = assistant.get_opponent_side()

    enemy_picks = assistant.draft.get_team_picks(
        enemy_side
    )

    if not enemy_picks:

        st.info(
            "Przeciwnik nie wybrał jeszcze bohaterów."
        )

        return

    current_locks = (
        assistant.get_opponent_locked_roles()
    )

    revision = st.session_state.widget_revision

    with st.form(
        key=f"opponent_roles_{revision}"
    ):

        selections = {}

        for champion in enemy_picks:

            roles = (
                manager.role_engine.get_champion_roles(
                    champion
                )
            )

            options = [None] + list(roles)

            current = current_locks.get(champion)

            index = (
                options.index(current)

                if current in options

                else 0
            )

            selections[champion] = st.selectbox(
                champion,

                options=options,

                index=index,

                format_func=lambda position: (
                    role_label(position)

                    if position is not None

                    else "Automatyczne rozpoznanie"
                ),

                key=(
                    f"enemy_role_{champion}_{revision}"
                )
            )

        submitted = st.form_submit_button(
            "Zapisz pozycje przeciwnika"
        )

    if submitted:

        locked_roles = {
            champion: position

            for champion, position
            in selections.items()

            if position is not None
        }

        valid = (
            manager.role_engine.is_composition_valid(
                enemy_picks,

                locked_roles=locked_roles
            )
        )

        if valid:

            assistant.opponent_locked_roles = (
                locked_roles
            )

            invalidate_analysis()

            st.success(
                "Zapisano pozycje przeciwnika."
            )

        else:

            st.error(
                "Przypisania powodują konflikt pozycji."
            )


# ==================================================
# STATYSTYKI KOMPOZYCJI
# ==================================================

def render_team_statistics(result, side):
    """Wyświetla statystyki wskazanej drużyny."""

    analysis = result[side]

    st.markdown(
        f"### {side.upper()} TEAM"
    )

    if not analysis["roles"]["valid"]:

        st.warning(
            "Nie udało się rozpoznać poprawnych "
            "pozycji bohaterów."
        )

    metric_1, metric_2, metric_3 = st.columns(3)

    metric_1.metric(
        "Champion WR",

        format_probability(
            analysis["champions"]["average_win_rate"]
        )
    )

    metric_2.metric(
        "Synergy WR",

        format_probability(
            analysis["synergies"]["average_win_rate"]
        )
    )

    metric_3.metric(
        "Counter WR",

        format_probability(
            analysis["counters"]["average_win_rate"]
        )
    )

    st.caption(
        "Wartości historyczne są wygładzone. "
        "50% może oznaczać również brak obserwacji."
    )

    if not analysis["picks"]:

        st.info(
            "Brak wybranych bohaterów."
        )

        return

    champion_records = (
        analysis["champions"]["champions"]
    )

    champion_rows = []

    for item in champion_records:

        champion_rows.append({
            "Bohater": item["champion"],

            "Win rate": format_probability(
                item["win_rate"]
            ),

            "Mecze": item["games"]
        })

    st.dataframe(
        pd.DataFrame(champion_rows),

        hide_index=True,

        width="stretch"
    )

    # Najlepsze i najgorsze historyczne pary.
    sections = [
        (
            "Najlepsze synergie",

            analysis["synergies"]["best"]
        ),

        (
            "Najsłabsze synergie",

            analysis["synergies"]["worst"]
        ),

        (
            "Korzystne zestawienia",

            analysis["counters"]["advantages"]
        ),

        (
            "Zagrożenia",

            analysis["counters"]["threats"]
        )
    ]

    for title, records in sections:

        with st.expander(title):

            if not records:

                st.caption(
                    "Brak wystarczających obserwacji."
                )

                continue

            rows = []

            for item in records:

                if "champion_1" in item:

                    pair = (
                        item["champion_1"]

                        + " + "

                        + item["champion_2"]
                    )

                else:

                    pair = (
                        item["champion"]

                        + " vs "

                        + item["opponent"]
                    )

                rows.append({
                    "Zestawienie": pair,

                    "Win rate": format_probability(
                        item["win_rate"]
                    ),

                    "Mecze": item["games"]
                })

            st.dataframe(
                pd.DataFrame(rows),

                hide_index=True,

                width="stretch"
            )


# ==================================================
# ANALIZA AKTUALNEJ KOMPOZYCJI
# ==================================================

def render_current_composition():
    """Analizuje rzeczywiste picki obu drużyn."""

    st.subheader("Aktualna kompozycja")

    try:

        result = (
            assistant.evaluate_current_composition()
        )

        blue_column, red_column = st.columns(2)

        with blue_column:

            render_team_statistics(
                result,

                "blue"
            )

        with red_column:

            render_team_statistics(
                result,

                "red"
            )

        st.caption(
            "Historyczne wyniki par bohaterów "
            "nie dowodzą związku przyczynowego "
            "ani przewagi w bezpośrednim matchupu."
        )

    except ValueError as error:

        st.warning(str(error))


# ==================================================
# ANALIZA PLANOWANEJ KOMPOZYCJI
# ==================================================

def render_planned_composition():
    """
    Ocenia plan względem potencjalnych kompozycji
    przeciwnika generowanych przez Beam Search.
    """

    st.subheader("Ocena planowanej kompozycji")

    if assistant.plan.is_empty():

        st.info(
            "Najpierw zdefiniuj planowaną kompozycję."
        )

        return

    if not assistant.is_plan_compatible():

        st.warning(
            "Najpierw popraw konflikty w planie."
        )

        return

    scenario_count = st.slider(
        "Liczba scenariuszy przeciwnika",

        min_value=1,

        max_value=10,

        value=5,

        key="plan_scenario_count"
    )

    if st.button(
        "Przeanalizuj plan",

        type="primary",

        width="stretch"
    ):

        st.session_state.plan_evaluation = None

        try:

            with st.spinner(
                "Generowanie kompozycji przeciwnika..."
            ):

                st.session_state.plan_evaluation = (
                    assistant.evaluate_planned_composition(
                        scenario_count=scenario_count
                    )
                )

        except ValueError as error:

            st.error(str(error))

    result = st.session_state.plan_evaluation

    if result is None:

        return

    summary = result["summary"]

    if not result["complete"]:

        st.warning(
            "Plan nie zawiera jeszcze pełnej kompozycji."
        )

    if summary["scenario_count"] == 0:

        st.warning(
            "Nie udało się wygenerować poprawnego "
            "scenariusza przeciwnika."
        )

        return

    metric_1, metric_2, metric_3 = st.columns(3)

    metric_1.metric(
        "Średnia estymacja",

        format_probability(
            summary["average_win_probability"]
        )
    )

    metric_2.metric(
        "Najmniej korzystny scenariusz",

        format_probability(
            summary["minimum_win_probability"]
        )
    )

    metric_3.metric(
        "Najkorzystniejszy scenariusz",

        format_probability(
            summary["maximum_win_probability"]
        )
    )

    st.caption(
        f"Wygenerowano "
        f"{summary['scenario_count']} scenariuszy. "
        "Wyniki są eksperymentalnymi estymacjami, "
        "a nie zweryfikowanymi szansami zwycięstwa."
    )

    for index, scenario in enumerate(
        result["scenarios"],

        start=1
    ):

        with st.expander(
            f"Scenariusz {index} – "

            f"{scenario['win_probability']:.2%}"
        ):

            columns = st.columns(5)

            roles = scenario["opponent_roles"]

            for position, column in zip(
                POSITIONS,

                columns
            ):

                with column:

                    champion = roles.get(position)

                    st.caption(
                        role_label(position)
                    )

                    st.image(
                        assets.get_icon(
                            champion,

                            size=120,

                            border_color=RED_COLOR
                            if assistant.own_side == "blue"
                            else BLUE_COLOR
                        ),

                        width=90
                    )

                    st.markdown(
                        f"**{champion or 'Brak'}**"
                    )

    st.divider()

    render_team_statistics(
        result["current_evaluation"],

        assistant.own_side
    )


# ==================================================
# PORÓWNYWANIE ALTERNATYWNYCH PICKÓW
# ==================================================

def render_comparison():
    """
    Porównuje aktualny plan z alternatywną
    kompozycją różniącą się jednym bohaterem.
    """

    st.subheader("Porównaj alternatywny pick")

    plan = assistant.get_plan()

    filled_positions = [
        position

        for position, champion in plan.items()

        if champion is not None
    ]

    if not filled_positions:

        st.info(
            "Najpierw wybierz bohaterów w planie."
        )

        return

    if not assistant.is_plan_compatible():

        st.warning(
            "Najpierw popraw niezgodności planu."
        )

        return

    position = st.selectbox(
        "Porównywana pozycja",

        options=filled_positions,

        format_func=role_label,

        key="comparison_position"
    )

    original = plan[position]

    own_picks = assistant.draft.get_team_picks(
        assistant.own_side
    )

    if original in own_picks:

        st.info(
            "Bohater został już rzeczywiście wybrany. "
            "Aby porównać jego alternatywę, trzeba "
            "cofnąć odpowiedni pick."
        )

        return

    unavailable = (
        assistant.get_unavailable_champions()
    )

    planned = {
        champion

        for champion in plan.values()

        if champion is not None
    }

    # Filtrujemy alternatywy niezgodne z planem.
    alternatives = []

    candidates = sorted(
        manager.role_engine.get_champions_for_role(
            position
        )
    )

    for candidate in candidates:

        if (
            candidate == original

            or candidate in unavailable

            or candidate in planned
        ):

            continue

        candidate_plan = assistant.plan.clone()

        try:

            candidate_plan.set_champion(
                position,

                candidate
            )

            if candidate_plan.is_compatible_with_draft(
                assistant.draft
            ):

                alternatives.append(candidate)

        except ValueError:

            continue

    if not alternatives:

        st.warning(
            "Brak dostępnych alternatyw."
        )

        return

    alternative = st.selectbox(
        f"Alternatywa dla {original}",

        alternatives,

        key=f"alternative_{position}_{original}"
    )

    if st.button(
        "Porównaj kompozycje",

        type="primary",

        width="stretch"
    ):

        st.session_state.comparison_result = None

        try:

            with st.spinner(
                "Porównywanie kompozycji..."
            ):

                st.session_state.comparison_result = (
                    assistant.compare_planned_pick(
                        position=position,

                        alternative_champion=alternative,

                        scenario_count=5
                    )
                )

        except ValueError as error:

            st.error(str(error))

    result = st.session_state.comparison_result

    if result is None:

        return

    # Nie pokazujemy wyników dla innej alternatywy
    # niż aktualnie wybrana w formularzu.
    if (
        result["position"] != position

        or result["alternative_champion"] != alternative
    ):

        st.info(
            "Naciśnij przycisk, aby obliczyć "
            "nowe porównanie."
        )

        return

    if result["scenario_count"] == 0:

        st.warning(
            "Brak poprawnych wspólnych scenariuszy."
        )

        return

    original_column, alternative_column = (
        st.columns(2)
    )

    with original_column:

        st.markdown(
            f"### {result['original_champion']}"
        )

        st.image(
            assets.get_icon(
                result["original_champion"],

                size=120,

                border_color=GOLD_COLOR
            ),

            width=100
        )

        st.metric(
            "Średnia estymacja",

            format_probability(
                result["average_original_probability"]
            )
        )

    with alternative_column:

        st.markdown(
            f"### {result['alternative_champion']}"
        )

        st.image(
            assets.get_icon(
                result["alternative_champion"],

                size=120
            ),

            width=100
        )

        st.metric(
            "Średnia estymacja",

            format_probability(
                result["average_alternative_probability"]
            ),

            delta=format_difference(
                result["win_difference_pp"]
            )
        )

    rows = []

    for index, comparison in enumerate(
        result["comparisons"],

        start=1
    ):

        rows.append({
            "Scenariusz": index,

            result["original_champion"]: (
                format_probability(
                    comparison["win_probability_a"]
                )
            ),

            result["alternative_champion"]: (
                format_probability(
                    comparison["win_probability_b"]
                )
            ),

            "Win difference": format_difference(
                comparison["win_difference_pp"]
            ),

            "Synergy difference": format_difference(
                comparison["synergy_difference_pp"]
            ),

            "Counter difference": format_difference(
                comparison["counter_difference_pp"]
            )
        })

    st.dataframe(
        pd.DataFrame(rows),

        width="stretch",

        hide_index=True
    )

    st.caption(
        result["model_warning"]
    )


# ==================================================
# HISTORIA DRAFTU
# ==================================================

def render_history():
    """Wyświetla chronologiczną historię decyzji."""

    st.subheader("Historia draftu")

    history = assistant.draft.history

    if not history:

        st.info(
            "Draft jeszcze się nie rozpoczął."
        )

        return

    rows = []

    for event in history:

        rows.append({
            "Krok": event["step"],

            "Drużyna": event["side"].upper(),

            "Akcja": event["action"].upper(),

            "Bohater": event["champion"]
        })

    st.dataframe(
        pd.DataFrame(rows),

        hide_index=True,

        width="stretch"
    )


# ==================================================
# GŁÓWNY INTERFEJS APLIKACJI
# ==================================================

def main():
    """
    Główna funkcja odpowiedzialna za rozmieszczenie
    wszystkich elementów interfejsu.
    """

    render_sidebar()

    render_header()

    render_win_estimation()

    render_current_turn()

    # Główny widok draftu:
    # Blue Team | Champion Pool | Red Team
    blue_column, pool_column, red_column = (
    st.columns(
        [2, 6, 2],
        gap="medium"
    )
)

    with blue_column:

        render_team("blue")

    with pool_column:

        render_champion_pool()

    with red_column:

        render_team("red")

    st.divider()

    # Dolny panel zawiera wszystkie narzędzia
    # analityczne naszego asystenta.
    (
        plan_tab,

        recommendations_tab,

        opponent_tab,

        analysis_tab,

        comparison_tab,

        history_tab

    ) = st.tabs([
        "Plan kompozycji",

        "Rekomendacje",

        "Intencje przeciwnika",

        "Analiza kompozycji",

        "Porównaj picki",

        "Historia draftu"
    ])

    with plan_tab:

        render_draft_plan()

    with recommendations_tab:

        render_recommendations()

    with opponent_tab:

        render_opponent_roles()

        st.divider()

        render_opponent_predictions()

    with analysis_tab:

        render_current_composition()

        st.divider()

        render_planned_composition()

    with comparison_tab:

        render_comparison()

    with history_tab:

        render_history()

    st.divider()

    st.caption(
        "LoL Draft Assistant — projekt edukacyjny. "
        "Portrety bohaterów pochodzą z Riot Data Dragon. "
        "Projekt nie jest oficjalnym produktem Riot Games."
    )


if __name__ == "__main__":

    main()