"""Interfejs LoL Draft Assistant. Modele i logika pozostają w src/."""
import time

import pandas as pd
import streamlit as st

from src.model_manager import ModelManager
from src.draft_assistant import DraftAssistant
from src.champion_assets import ChampionAssets
from src.draft_state import POSITIONS
from src.database import DraftDatabase
import sqlite3

st.set_page_config(page_title="LoL Draft Assistant", page_icon="⚔️", layout="wide")
BLUE, RED, GOLD, GREEN = "#3995F9", "#EF5350", "#C8AA6E", "#4ADE80"
ROLES = dict(zip(POSITIONS, ["TOP", "JNG", "MID", "ADC", "SUP"]))
FILTERS = {"ALL": None, **{v: k for k, v in ROLES.items()}}
STATUS = {"occupied": "Obsadzona", "open": "Wolna", "flexible": "Flex / niepewna", "unknown": "Nieznana"}


@st.cache_resource
def load_manager():
    return ModelManager()


@st.cache_resource
def load_assets():
    return ChampionAssets()


@st.cache_resource
def load_database():
    return DraftDatabase()


manager, assets = load_manager(), load_assets()
db = load_database()
# Stan draftu jest osobny dla każdej sesji, modele pozostają w cache.
if "assistant" not in st.session_state:
    st.session_state.assistant = DraftAssistant(manager=manager)

a = st.session_state.assistant
s = st.session_state
if "db_session_id" not in s:
    s.db_session_id = db.create_session(a.own_side, a.draft.blue_first_pick)


def save_analysis(kind, result, **parameters):
    """Zapisujemy stan dokładnie z chwili analizy, nie przy każdym rerun."""
    inputs = a.get_state()
    inputs["locked_plan_positions"] = a.plan.get_locked_positions()
    inputs["parameters"] = parameters
    try:
        db.save_prediction(s.db_session_id, a.draft.current_step, kind, inputs, result)
    except (sqlite3.Error, TypeError, ValueError) as exc:
        st.warning(f"Nie udało się zapisać analizy: {exc}")

for key, value in {
    "selected_champion": None, "recommendations": None, "rec_position": None,
    "opponent_predictions": None, "plan_evaluation": None, "comparison_result": None,
    "ban_evaluation": None, "widget_revision": 0, "draft_message": None,
    "rec_time": None, "win_history": None,
}.items():
    if key not in s:
        s[key] = value

st.html("""
<style>
.block-container {max-width:1800px;padding:1.5rem 2rem 2rem;}
.main-title {text-align:center;color:#C8AA6E;font-size:32px;font-weight:800;letter-spacing:3px;}
.subtitle {text-align:center;color:#8494AA;font-size:11px;margin-bottom:12px;}
.team-title {text-align:center;font-size:17px;font-weight:800;padding:8px;border:1px solid;border-radius:6px;letter-spacing:2px;}
.turn {text-align:center;padding:9px;border:1px solid;border-radius:6px;background:#151E2B;font-size:14px;font-weight:700;}
.win-bar {display:flex;overflow:hidden;height:30px;border-radius:6px;background:#1F2937;}
.win-bar div {display:flex;align-items:center;padding:0 10px;box-sizing:border-box;font-size:13px;font-weight:bold;color:white;}
.blue-bar {background:linear-gradient(90deg,#174F91,#3995F9);}
.red-bar {background:linear-gradient(90deg,#EF5350,#912B37);justify-content:flex-end;}
div[data-testid="stImage"] img {border-radius:4px;}
.st-key-champion_pool_scroll div[data-testid="stVerticalBlock"] {gap:.3rem;}
.st-key-champion_pool_scroll button {min-height:27px;padding:3px 2px;font-size:10px;line-height:1.15;}
.st-key-champion_pool_scroll button p {font-size:10px;overflow-wrap:anywhere;}
.st-key-champion_pool_scroll div[data-testid="stImage"] {margin:0 auto;}
</style>
""")


def pct(value):
    return "Brak danych" if value is None else f"{value:.2%}"


def pp(value):
    return "Brak danych" if value is None else f"{value:+.2f} p.p."


def invalidate():
    """Nie pokazujemy wyników obliczonych dla poprzedniego stanu."""
    for key in ("recommendations", "opponent_predictions", "plan_evaluation",
                "comparison_result", "ban_evaluation", "rec_time"):
        s[key] = None


def select(champion):
    s.selected_champion = champion
    s.ban_evaluation = None


def apply():
    try:
        event = a.apply_action(s.selected_champion)
        s.draft_message = ("success", f"{event['side'].upper()} – {event['action'].upper()}: {event['champion']}")
        select(None)
        invalidate()
        s.win_history = None
    except ValueError as exc:
        s.draft_message = ("error", str(exc))


def undo():
    if a.undo_action() is not None:
        select(None)
        invalidate()
        s.widget_revision += 1
        s.win_history = None


def reset(side, first, keep):
    a.reset(own_side=side, blue_first_pick=first == "blue", keep_plan=keep)
    s.db_session_id = db.create_session(a.own_side, a.draft.blue_first_pick)
    select(None)
    invalidate()
    s.widget_revision += 1
    s.win_history = None


def sidebar():
    with st.sidebar:
        st.header("Konfiguracja draftu")
        side = st.radio("Nasza drużyna", ["blue", "red"],
                        index=int(a.own_side == "red"), format_func=str.upper)
        first = st.radio("Pierwszy pick", ["blue", "red"],
                         index=int(not a.draft.blue_first_pick), format_func=str.upper)
        keep = st.checkbox("Zachowaj plan po resecie", value=True)
        st.button("Rozpocznij nowy draft", type="primary", width="stretch",
                  on_click=reset, args=(side, first, keep))
        st.divider()
        info = assets.get_asset_info()
        st.write(f"Bohaterowie: {len(a.get_champions())}")
        st.write(f"Portrety: {info['available_icons']}")
        st.write(f"Data Dragon: {info['version']}")
        with st.expander("Informacje o modelach"):
            st.json(a.get_model_info())


def header():
    st.html('<div class="main-title">LOL DRAFT ASSISTANT</div><div class="subtitle">COMPOSITION ANALYSIS • MACHINE LEARNING • DRAFT RECOMMENDATIONS</div>')
    p = a.predict_win()
    win_key = (s.db_session_id, tuple(a.draft.state.items()))
    if s.get("last_saved_win") != win_key:
        save_analysis("win", p)
        s.last_saved_win = win_key
    b, r = p["blue"] * 100, p["red"] * 100
    st.html(f'<div class="win-bar"><div class="blue-bar" style="width:{b:.4f}%">BLUE {b:.1f}%</div><div class="red-bar" style="width:{r:.4f}%">{r:.1f}% RED</div></div>')
    st.caption("Eksperymentalna estymacja • test ROC AUC: 0,504 • wynik pomocniczy, nie potwierdzona szansa wygranej.")
    action = a.get_next_action()
    if action:
        color = BLUE if action["side"] == "blue" else RED
        team = "NASZA DRUŻYNA" if a.is_own_turn() else "PRZECIWNIK"
        st.html(f'<div class="turn" style="border-color:{color}"><span style="color:{color}">{action["side"].upper()} TEAM</span> &nbsp; | &nbsp; {action["action"].upper()} {action["number"]} &nbsp; | &nbsp; {team} &nbsp; | &nbsp; KROK {action["step"]}/20</div>')
    else:
        st.success("Draft zakończony — 20/20")
    st.progress(a.draft.current_step / 20)


def plan_strip():
    """Plan jest widoczny podczas całego draftu, bez zmiany zakładki."""
    with st.container(border=True):
        st.markdown("**Nasza planowana kompozycja**")
        for pos, col in zip(POSITIONS, st.columns(5)):
            with col:
                champ = a.get_plan()[pos]
                left, right = st.columns([1, 2], gap="small")
                left.image(assets.get_icon(champ, size=80, border_color=GOLD if champ else None), width=48)
                right.caption(f"{ROLES[pos]} • {'🔒' if a.plan.is_locked(pos) else ''}")
                right.write(champ or "—")
                if champ:
                    right.caption(str(a.plan.get_champion_status(a.draft, pos)))
        if not a.is_plan_compatible():
            st.warning("Plan koliduje z aktualnym draftem. Możesz go poprawić w zakładce Plan.")


def team_panel(side):
    color = BLUE if side == "blue" else RED
    st.html(f'<div class="team-title" style="color:{color};background:{"#14283F" if side=="blue" else "#381D25"}">{side.upper()} TEAM</div>')
    picks, bans = a.draft.get_team_picks(side), a.draft.get_team_bans(side)
    st.caption("Nasza drużyna" if side == a.own_side else "Przeciwnik")
    for i in range(5):
        champ = picks[i] if i < len(picks) else None
        left, right = st.columns([1, 2], gap="small")
        left.image(assets.get_icon(champ, size=96, border_color=color if champ else None), width=64)
        right.write(champ or f"PICK {i+1}")
        if champ:
            right.caption(" / ".join(ROLES.get(p, p) for p in manager.role_engine.get_champion_roles(champ)))
    st.markdown("**Bany**")
    for i, col in enumerate(st.columns(5, gap="small")):
        champ = bans[i] if i < len(bans) else None
        col.image(assets.get_icon(champ, size=80, banned=bool(champ)), width=40)
        col.caption(champ or f"B{i+1}")


def champion_pool():
    st.subheader("Champion Pool")
    left, right = st.columns([3, 1])
    search = left.text_input("Wyszukaj", placeholder="Wyszukaj bohatera...", label_visibility="collapsed")
    only = right.checkbox("Tylko dostępni")
    role = st.radio("Pozycja", list(FILTERS), horizontal=True, label_visibility="collapsed")
    unavailable = a.get_unavailable_champions()
    banned = set(a.draft.get_team_bans("blue") + a.draft.get_team_bans("red"))
    planned = set(a.plan.get_planned_champions())
    recommended = {x["champion"] for x in (s.recommendations or [])}
    champs = [c for c in a.get_champions() if search.casefold() in c.casefold()
              and (not only or c not in unavailable)
              and (FILTERS[role] is None or FILTERS[role] in manager.role_engine.get_champion_roles(c))]
    st.caption(f"Wyświetlani: {len(champs)} | Dostępni: {len(a.get_available_champions())}")
    with st.container(height=430, border=True, key="champion_pool_scroll"):
        if not champs:
            st.info("Nie znaleziono bohaterów.")
        for start in range(0, len(champs), 8):
            for col, champ in zip(st.columns(8, gap="small"), champs[start:start+8]):
                with col:
                    border = "#FFFFFF" if champ == s.selected_champion else GOLD if champ in planned else GREEN if champ in recommended else None
                    st.image(assets.get_icon(champ, size=96, grayscale=champ in unavailable,
                                             banned=champ in banned, border_color=border), width=64)
                    st.button(champ, key=f"pool_{champ}", width="stretch",
                              disabled=champ in unavailable or a.is_finished(), on_click=select, args=(champ,))
    selected_panel()


def selected_panel():
    champ, action = s.selected_champion, a.get_next_action()
    if champ:
        st.markdown(f"**Wybrano: {champ}**")
        stats = manager.champion_statistics.get_champion(champ)
        st.caption(f"Historyczny WR {pct(stats['win_rate'])} • {stats['games']} meczów")
        if action and action["action"] == "ban" and a.is_own_turn():
            if champ in a.plan.get_planned_champions():
                st.warning("Ten ban koliduje z Twoim planem. Nadal możesz go świadomie wykonać.")
            cached = next((x for x in (s.recommendations or []) if x["champion"] == champ), None)
            if cached:
                for reason in cached.get("reasons", []):
                    st.caption(reason)
                for warning in cached.get("warnings", []):
                    st.warning(warning)
            if st.button("Oceń ten ban", key="evaluate_ban"):
                try:
                    with st.spinner("Analiza bana..."):
                        s.ban_evaluation = a.evaluate_ban(champ)
                        save_analysis("ban_evaluation", s.ban_evaluation, champion=champ)
                except ValueError as exc:
                    st.warning(str(exc))
            result = s.ban_evaluation
            if result and result["champion"] == champ:
                if "score" in result:
                    st.write(f"Ocena bana: {result['score']:.1f}/100 • miejsce {result.get('rank', '—')}")
                for reason in result.get("reasons", []):
                    st.caption(reason)
                for warning in result.get("warnings", []):
                    st.warning(warning)
    else:
        st.caption("Wybierz bohatera z galerii lub rekomendacji.")
    left, right = st.columns([2, 1])
    left.button(f"Zatwierdź {action['action'].upper()}" if action else "Draft zakończony",
                type="primary", width="stretch", on_click=apply,
                disabled=not action or not champ or champ in a.get_unavailable_champions())
    right.button("Cofnij", width="stretch", on_click=undo, disabled=a.draft.current_step == 0)
    if s.draft_message:
        # Zgodność również ze stanem sesji poprzedniej wersji.
        kind, msg = s.draft_message if isinstance(s.draft_message, tuple) else ("info", str(s.draft_message))
        getattr(st, kind)(msg)
        s.draft_message = None


def recommendations():
    """Jedno obliczenie zasila szybki ranking i szczegóły."""
    st.subheader("Rekomendacje aktualnego ruchu")
    action = a.get_next_action()
    if not action or not a.is_own_turn():
        st.info("Brak naszego ruchu. Intencje przeciwnika znajdziesz niżej.")
        return
    position = None
    if action["action"] == "pick":
        position = st.selectbox("Pozycja", [None] + list(POSITIONS),
                                format_func=lambda p: ROLES[p] if p else "Dowolna")
    if s.rec_position != position:
        s.recommendations = None
        s.rec_time = None
        s.rec_position = position
        st.rerun()
    if st.button(f"Oblicz rekomendacje {action['action'].upper()}", type="primary"):
        s.recommendations = None
        try:
            start = time.perf_counter()
            with st.spinner("Obliczanie rekomendacji..."):
                s.recommendations = a.recommend_next_action(top_k=10, position=position)
                save_analysis(action["action"] + "_recommendations", s.recommendations, top_k=10, position=position)
            s.rec_time = time.perf_counter() - start
            st.rerun()
        except ValueError as exc:
            st.warning(str(exc))
    if s.recommendations is None:
        return
    if not s.recommendations:
        st.info("Brak poprawnych rekomendacji.")
        return
    st.caption(f"Ocena strategiczna 0–100, nie prawdopodobieństwo wygranej. Czas: {s.rec_time or 0:.2f} s")
    for rank, (col, item) in enumerate(zip(st.columns(5), s.recommendations[:5]), 1):
        with col:
            champ = item["champion"]
            st.image(assets.get_icon(champ, size=96, border_color=GREEN), width=64)
            st.write(f"**{rank}. {champ}**")
            st.write(f"{item['score']:.1f}/100")
            st.button("Wybierz", key=f"quick_{champ}", on_click=select, args=(champ,))
    with st.expander("Pełny ranking i uzasadnienia"):
        for i, item in enumerate(s.recommendations, 1):
            champ = item["champion"]
            st.markdown(f"**{i}. {champ} — {item['score']:.1f}/100**")
            for reason in item.get("reasons", []):
                st.caption(reason)
            for warning in item.get("warnings", []):
                st.warning(warning)
            if item.get("components"):
                st.write(item["components"])
            if item.get("weights"):
                st.caption(f"Wagi: {item['weights']}")
            st.button("Wybierz", key=f"detail_{champ}", on_click=select, args=(champ,))


def plan_editor():
    st.subheader("Plan kompozycji")
    rev = s.widget_revision
    current = a.get_plan()
    with st.form(f"plan_{rev}"):
        choices, locks = {}, {}
        for pos, col in zip(POSITIONS, st.columns(5)):
            with col:
                options = [None] + sorted(manager.role_engine.get_champions_for_role(pos))
                choices[pos] = st.selectbox(ROLES[pos], options,
                    index=options.index(current[pos]) if current[pos] in options else 0,
                    format_func=lambda c: c or "Brak preferencji", key=f"pref_{pos}_{rev}")
                locks[pos] = st.checkbox("Zablokuj", value=a.plan.is_locked(pos), key=f"lock_{pos}_{rev}")
        save = st.form_submit_button("Zapisz plan", type="primary")
    if save:
        try:
            plan = a.plan.clone()
            plan.clear()
            for pos, champ in choices.items():
                if champ:
                    plan.set_champion(pos, champ, locked=locks[pos])
                elif locks[pos]:
                    raise ValueError("Nie można zablokować pustej pozycji.")
            if not plan.is_valid():
                raise ValueError("Niepoprawny plan.")
            a.plan = plan
            invalidate()
            s.widget_revision += 1
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
    if st.button("Wyczyść plan"):
        a.clear_plan()
        invalidate()
        s.widget_revision += 1
        st.rerun()


def opponent_role_summary():
    """Pokazuje obsadzenie ról i możliwych bohaterów, również przy flex pickach."""
    analysis = a.analyze_opponent_roles()
    for pos, col in zip(POSITIONS, st.columns(5)):
        row = analysis.get("roles", {}).get(pos, {})
        status = row.get("status", "unknown")
        col.caption(ROLES[pos])
        col.write(STATUS.get(status, status))
        if row.get("possible_champions"):
            col.caption(" / ".join(row["possible_champions"]))


def opponent_panel():
    st.subheader("Pozycje i intencje przeciwnika")
    enemy = a.draft.get_team_picks(a.get_opponent_side())
    locks = a.get_opponent_locked_roles()
    if enemy:
        with st.form(f"enemy_roles_{s.widget_revision}"):
            chosen = {}
            for champ in enemy:
                options = [None] + list(manager.role_engine.get_champion_roles(champ))
                chosen[champ] = st.selectbox(champ, options,
                    index=options.index(locks.get(champ)) if locks.get(champ) in options else 0,
                    format_func=lambda p: ROLES[p] if p else "Automatycznie")
            save = st.form_submit_button("Zapisz pozycje przeciwnika")
        if save:
            new_locks = {c: p for c, p in chosen.items() if p}
            if manager.role_engine.is_composition_valid(enemy, locked_roles=new_locks):
                a.opponent_locked_roles = new_locks
                invalidate()
                st.rerun()
            else:
                st.error("Konflikt pozycji przeciwnika.")
    if st.button("Przewiduj picki przeciwnika", disabled=a.is_finished(), type="primary"):
        try:
            s.opponent_predictions = a.predict_opponent(top_k=5)
            save_analysis("opponent_intent", s.opponent_predictions, top_k=5)
        except ValueError as exc:
            st.warning(str(exc))
    result = s.opponent_predictions
    if result:
        if not result["valid"]:
            st.warning("Niepoprawne przypisanie ról.")
        else:
            st.caption("Rozkłady prawdopodobieństwa osobno dla każdej pozycji.")
            for pos, col in zip(POSITIONS, st.columns(5)):
                with col:
                    st.markdown(f"**{ROLES[pos]}**")
                    for item in result["predictions"].get(pos, []):
                        st.image(assets.get_icon(item["champion"], size=80), width=48)
                        st.write(f"{item['champion']} • {pct(item['probability'])}")
    if a.get_next_action() and not a.is_own_turn() and a.get_next_action()["action"] == "pick":
        if st.button("Przewiduj następny pick"):
            next_pick = a.predict_opponent_next_pick(top_k=10)
            save_analysis("opponent_next_pick", next_pick, top_k=10)
            st.dataframe(pd.DataFrame(next_pick), hide_index=True)


def statistics(result, side):
    data = result[side]
    st.markdown(f"**{side.upper()} TEAM**")
    if not data["roles"]["valid"]:
        st.warning("Brak poprawnego przypisania pozycji.")
    for col, key, title in zip(st.columns(3), ["champions", "synergies", "counters"], ["Champion WR", "Synergy WR", "Counter WR"]):
        col.metric(title, pct(data[key]["average_win_rate"]))
    st.caption("50% może oznaczać brak obserwacji. Statystyki nie dowodzą przyczynowości.")
    st.dataframe(pd.DataFrame(data["champions"]["champions"]), hide_index=True)
    for title, records in [
        ("Najlepsze synergie", data["synergies"]["best"]),
        ("Najsłabsze synergie", data["synergies"]["worst"]),
        ("Korzystne zestawienia", data["counters"]["advantages"]),
        ("Zagrożenia", data["counters"]["threats"]),
    ]:
        with st.expander(title):
            if records:
                st.dataframe(pd.DataFrame(records), hide_index=True)
            else:
                st.caption("Brak wystarczających obserwacji.")


def analysis_panel():
    st.subheader("Aktualna kompozycja")
    try:
        result = a.evaluate_current_composition()
        for side, col in zip(["blue", "red"], st.columns(2)):
            with col:
                statistics(result, side)
    except ValueError as exc:
        st.warning(str(exc))
    st.subheader("Ocena planu")
    if a.plan.is_empty() or not a.is_plan_compatible():
        st.info("Zdefiniuj poprawny plan kompozycji.")
        return
    count = st.slider("Liczba scenariuszy", 1, 10, 5)
    if st.button("Przeanalizuj plan", type="primary"):
        s.plan_evaluation = None
        try:
            with st.spinner("Generowanie scenariuszy..."):
                s.plan_evaluation = a.evaluate_planned_composition(scenario_count=count)
                save_analysis("plan_evaluation", s.plan_evaluation, scenario_count=count)
        except ValueError as exc:
            st.error(str(exc))
    result = s.plan_evaluation
    if result:
        summary = result["summary"]
        if not result["complete"]:
            st.warning("Plan nie zawiera pełnej kompozycji.")
        if not summary["scenario_count"]:
            st.warning("Brak poprawnych scenariuszy.")
        else:
            for col, key, title in zip(st.columns(3), ["average_win_probability", "minimum_win_probability", "maximum_win_probability"], ["Średnia", "Minimum", "Maksimum"]):
                col.metric(title, pct(summary[key]))
            st.caption(f"{summary['scenario_count']} scenariuszy; nie jest to przedział ufności.")
            for i, scenario in enumerate(result["scenarios"], 1):
                with st.expander(f"Scenariusz {i} • {pct(scenario['win_probability'])}"):
                    for pos, col in zip(POSITIONS, st.columns(5)):
                        champ = scenario["opponent_roles"].get(pos)
                        col.image(assets.get_icon(champ, size=96), width=72)
                        col.caption(f"{ROLES[pos]} • {champ or '—'}")
        statistics(result["current_evaluation"], a.own_side)


def comparison_panel():
    st.subheader("Porównaj alternatywny pick")
    if not a.is_plan_compatible():
        st.info("Popraw plan przed porównaniem.")
        return
    plan = a.get_plan()
    own = a.draft.get_team_picks(a.own_side)
    positions = [p for p, c in plan.items() if c and c not in own]
    if not positions:
        st.info("Zaplanuj bohatera, który nie został jeszcze wybrany.")
        return
    pos = st.selectbox("Porównywana pozycja", positions, format_func=lambda p: ROLES[p])
    original = plan[pos]
    alternatives = []
    for champ in sorted(manager.role_engine.get_champions_for_role(pos)):
        if champ in a.get_unavailable_champions() or champ in plan.values():
            continue
        copy = a.plan.clone()
        try:
            copy.set_champion(pos, champ)
            if copy.is_compatible_with_draft(a.draft):
                alternatives.append(champ)
        except ValueError:
            continue
    if not alternatives:
        st.info("Brak dostępnych alternatyw.")
        return
    alternative = st.selectbox(f"Alternatywa dla {original}", alternatives)
    if st.button("Porównaj kompozycje", type="primary"):
        s.comparison_result = None
        try:
            with st.spinner("Porównanie wspólnych scenariuszy..."):
                s.comparison_result = a.compare_planned_pick(pos, alternative, scenario_count=5)
                save_analysis("pick_comparison", s.comparison_result, position=pos, alternative=alternative, scenario_count=5)
        except ValueError as exc:
            st.warning(str(exc))
    result = s.comparison_result
    if result and result["position"] == pos and result["alternative_champion"] == alternative:
        if not result["scenario_count"]:
            st.warning("Brak wspólnych scenariuszy.")
            return
        left, right = st.columns(2)
        left.image(assets.get_icon(original, size=96), width=80)
        left.metric(original, pct(result["average_original_probability"]))
        right.image(assets.get_icon(alternative, size=96), width=80)
        right.metric(alternative, pct(result["average_alternative_probability"]), pp(result["win_difference_pp"]))
        st.dataframe(pd.DataFrame([
            {"Scenariusz": i, original: pct(x["win_probability_a"]), alternative: pct(x["win_probability_b"]),
             "Różnica": pp(x["win_difference_pp"]), "Synergia": pp(x["synergy_difference_pp"]),
             "Counter": pp(x["counter_difference_pp"])}
            for i, x in enumerate(result["comparisons"], 1)
        ]), hide_index=True)
        st.caption(result["model_warning"])


def history_panel():
    st.subheader("Historia draftu")
    st.dataframe(pd.DataFrame(a.draft.history), hide_index=True)
    # Odtwarzamy wyłącznie dokonane ruchy w osobnej kopii draftu.
    # Reset i undo unieważniają wykres, więc nie pokazuje cofniętych ruchów.
    if st.button("Oblicz wykres estymacji"):
        with st.spinner("Odtwarzanie kolejnych etapów..."):
            replay = manager.create_draft(blue_first_pick=a.draft.blue_first_pick)
            rows = []
            p = manager.predict_win(replay)
            rows.append({"Krok": 0, "Blue": p["blue"] * 100, "Red": p["red"] * 100})
            for event in a.draft.history:
                replay.apply_action(event["champion"])
                p = manager.predict_win(replay)
                rows.append({"Krok": replay.current_step, "Blue": p["blue"] * 100, "Red": p["red"] * 100})
            s.win_history = rows
    if s.win_history:
        st.line_chart(pd.DataFrame(s.win_history).set_index("Krok"), color=[BLUE, RED])
        st.caption("Estymacja modelu (%) dla kolejnych etapów; nie przyczynowy wpływ decyzji.")


def database_history_panel():
    """Historia jest odczytywana z dysku, również po restarcie Streamlit."""
    st.subheader("Zapisane analizy — SQLite")
    sessions = db.list_sessions()
    if not sessions:
        st.info("Brak zapisanych draftów.")
        return
    by_id = {row["id"]: row for row in sessions}
    session_id = st.selectbox("Draft", list(by_id),
        format_func=lambda key: (
            f"{by_id[key]['created_at']} UTC | {by_id[key]['own_side'].upper()} | "
            f"{by_id[key]['prediction_count']} analiz | {key[:8]}"
        ))
    records = db.get_predictions(session_id)
    if not records:
        st.info("Brak analiz dla tego draftu.")
        return
    st.dataframe(pd.DataFrame([
        {"ID": r["id"], "Czas UTC": r["created_at"], "Krok": r["step"],
         "Typ": r["kind"]} for r in records
    ]), hide_index=True)
    by_prediction = {r["id"]: r for r in records}
    selected = st.selectbox("Szczegóły analizy", list(by_prediction))
    record = by_prediction[selected]
    with st.expander("Dane wejściowe"):
        st.json(record["inputs"])
    with st.expander("Wynik"):
        st.json(record["result"])


def main():
    sidebar()
    header()
    plan_strip()
    blue, pool, red = st.columns([2, 6, 2], gap="medium")
    with blue:
        team_panel("blue")
    with pool:
        champion_pool()
    with red:
        team_panel("red")
    with st.container(border=True):
        st.markdown("**Obsadzenie pozycji przeciwnika**")
        opponent_role_summary()
    recommendations()
    st.divider()
    tabs = st.tabs(["Plan", "Intencje przeciwnika", "Analiza", "Porównaj picki", "Historia", "Baza danych"])
    for tab, render in zip(tabs, [plan_editor, opponent_panel, analysis_panel, comparison_panel, history_panel, database_history_panel]):
        with tab:
            render()
    st.divider()
    st.caption("Projekt edukacyjny • Portrety: Riot Data Dragon • Nie jest oficjalnym produktem Riot Games.")


if __name__ == "__main__":
    main()
