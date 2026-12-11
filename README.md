# LoL Draft Assistant

Hybrydowy system wspomagania decyzji podczas fazy picków i banów w League of Legends. Projekt zaliczeniowy z przedmiotu **Systemy Sztucznej Inteligencji**.

## Cel projektu

Celem jest wspieranie użytkownika w budowaniu kompozycji drużyny, a nie automatyczne podejmowanie decyzji ani bezbłędne przewidywanie wyniku meczu. System łączy uczenie maszynowe, historyczne statystyki, reguły poprawności draftu oraz algorytmy przeszukiwania.

## Funkcjonalności

- Obsługa 20 ruchów draftu (po 5 picków i 5 banów na drużynę), obu stron i pierwszego picku.
- Planowanie własnej kompozycji oraz blokowanie preferencji na pięciu pozycjach.
- Rekomendacje picków i banów z oceną strategiczną i uzasadnieniem.
- Pierwsze bany uwzględniają planowane picki; kolejne także aktualne kompozycje.
- Przewidywanie potencjalnych wyborów przeciwnika na wolnych pozycjach.
- Rozpoznawanie flex picków, ręczne przypisywanie pozycji i filtrowanie niedostępnych bohaterów.
- Analiza historycznych synergii, zestawień z przeciwnikiem i liczby obserwacji.
- Generowanie scenariuszy przeciwnika i porównywanie alternatywnych kompozycji.
- Eksperymentalna estymacja wyniku meczu oraz wykres jej zmian podczas draftu.
- Interfejs Streamlit z przewijaną galerią 173 bohaterów, wyszukiwarką i historią ruchów.

## Instalacja i uruchomienie

Środowisko, w którym rozwijano projekt: Ubuntu, Python 3.14.4. Zalecane jest zachowanie wersji bibliotek z `requirements.txt`, szczególnie scikit-learn, ze względu na zapisane modele.

W katalogu głównym projektu:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

W systemie Windows aktywacja środowiska w PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Projekt wymaga zapisanych modeli w katalogu `models/`, w szczególności:

- `win_predictor.joblib`
- `pick_predictor.joblib`
- `ban_predictor.joblib`
- `draft_intent_predictor.joblib`

Należy korzystać wyłącznie z zaufanych plików modeli. Nie trzeba ponownie trenować modeli, jeśli są dostarczone wraz z projektem.

Jeżeli portrety nie zostały dołączone, pobierz je:

```bash
python scripts/download_champion_icons.py
```

Uruchom aplikację:

```bash
python -m streamlit run app.py
```

Adres lokalny: http://localhost:8501

## Dane i przygotowanie zbioru

Źródło: [Oracle's Elixir](https://oracleselixir.com/), zbiór profesjonalnych meczów League of Legends z 2026 roku.

| Parametr | Wartość |
|---|---:|
| Mecze przed czyszczeniem | 9 957 |
| Mecze po usunięciu niekompletnych rekordów | 9 720 |
| Mecze po dodatkowej kontroli poprawności draftu | 9 716 |
| Bohaterowie | 173 |
| Training | 6 801 meczów |
| Validation | 1 457 meczów |
| Test | 1 458 meczów |

Z danych wyodrębniono picki, bany, ich kolejność, stronę i pierwszy pick, pozycje bohaterów oraz wynik meczu. Usunięto niekompletne mecze i przypadki powtarzających się banów. Dane podzielono chronologicznie na poziomie meczu, aby stany tego samego draftu nie trafiały do różnych zbiorów.

Dla predykcji picków i banów utworzono po 10 stanów uczących na mecz, a dla predykcji wyniku 21 stanów (od pustego do kompletnego draftu). Wejściem jest stan znany na danym etapie, bez przyszłych decyzji.

Zastosowano One-Hot Encoding, Multi-Hot Encoding, standaryzację, regularyzację oraz cechy historyczne: skuteczność bohaterów, synergie i zestawienia przeciwko przeciwnikowi. W treningu cechy historyczne obliczano na podstawie wcześniejszych meczów; dla walidacji i testu używano statystyk treningowych.

## Modele i wyniki

Porównywano regresję logistyczną, drzewa decyzyjne, las losowy oraz modele bazowe (Dummy Classifier i popularność bohaterów). Wybór modeli oparto na walidacji; poniżej podano wyniki testowe.

### Win Predictor — Random Forest Extended

| Metryka | Model | Dummy Classifier |
|---|---:|---:|
| Accuracy | 52,86% | 52,40% |
| Balanced Accuracy | 51,17% | 50,00% |
| F1 | 0,6574 | 0,6877 |
| ROC AUC | 0,5040 | 0,5000 |
| Log Loss | 0,6949 | 0,6921 |
| Brier Score | 0,25085 | 0,24947 |

Model ma zdolność rozróżniania zwycięzców zbliżoną do losowej. Nie jest podstawą do wiarygodnego przewidywania wyniku meczu, dlatego stanowi tylko pomocniczy sygnał rekomendacji. W szczególności nie wykazano, że zmiana rekomendowanego picku lub bana przyczynowo zwiększa szansę zwycięstwa.

### Pick Predictor — Logistic Regression Scaled

| Metryka | Model | Popularity Baseline |
|---|---:|---:|
| Top-1 | 10,77% | 4,36% |
| Top-3 | 21,67% | 11,98% |
| Top-5 | 29,67% | 18,34% |
| Top-10 | 43,90% | 33,22% |
| Log Loss | 4,0465 | 4,3375 |

Model poprawia trafność listy potencjalnych wyborów względem popularności. Top-k oznacza udział przypadków, w których rzeczywisty wybór znalazł się wśród k najwyżej ocenionych bohaterów.

### Ban Predictor — Logistic Regression Scaled (eksperymentalny)

| Metryka | Model | Popularity Baseline |
|---|---:|---:|
| Top-1 | 4,55% | 3,40% |
| Top-3 | 14,43% | 9,16% |
| Top-5 | 22,11% | 17,34% |
| Top-10 | 35,63% | 31,76% |
| Log Loss | 4,2869 | 4,4091 |

Przewidywanie historycznych banów różni się od strategicznego rekomendowania banów. W aplikacji wykorzystano osobny Ban Engine, który uwzględnia potencjalne picki przeciwnika i własny plan.

### Hybrid Draft Intent Predictor

Modele pozycyjne przewidują bohaterów, których przeciwnik może wybrać na każdą pozycję. Porównano wykorzystanie kontekstu draftu, własnych banów, wszystkich banów i popularności.

| Pozycja | Wczesny model | Późny model |
|---|---|---|
| TOP | Own Bans Only | Early Intent Transfer |
| JNG | Own Bans Only | Popularity Baseline |
| MID | Own Bans Only | Popularity Baseline |
| ADC | Popularity Baseline | Popularity Baseline |
| SUP | Own Bans Only | Early Intent Transfer |

Wybór prostszego modelu tam, gdzie osiągał lepsze wyniki walidacyjne, ogranicza nadmierne dopasowanie. Pełne wyniki eksperymentów znajdują się w `results/`.

## Algorytmy rekomendacyjne

- **Role Engine:** rekurencyjne przeszukiwanie możliwych przypisań bohaterów do różnych pozycji; uwzględnia flex picki.
- **Champion Statistics:** wygładzanie historycznych win rate'ów bohaterów i par, z neutralnym priorem 0,5 oraz parametrem wygładzania 20.
- **Pick Engine:** ranking łączący dostępność, preferencje, statystyki kompozycji i sygnały modelowe.
- **Ban Engine:** ranking strategiczny z wagami zależnymi od fazy draftu. Chroni własne planowane picki oraz wyklucza niedostępne postacie i bohaterów niepasujących do wolnych ról przeciwnika.
- **Composition Evaluator:** porównuje składy w tych samych hipotetycznych scenariuszach przeciwnika. Beam Search ogranicza liczbę rozważanych częściowych kompozycji.

Ocena strategiczna 0–100 jest wynikiem heurystycznym, nie prawdopodobieństwem zwycięstwa.

## Architektura

```text
Streamlit (app.py)
        |
DraftAssistant (Facade)
        |
        +-- DraftState / DraftPlan
        +-- PickEngine / BanEngine
        +-- CompositionEvaluator
        +-- ModelManager
              +-- modele ML
              +-- DraftIntentPredictor
              +-- RoleEngine
              +-- ChampionStatistics
```

## Struktura projektu

```text
LoLDraftAssistant/
├── app.py
├── .streamlit/config.toml
├── assets/champions/      # portrety i manifest
├── data/                 # dane wejściowe i przetworzone
├── models/               # modele końcowe i eksperymentalne
├── notebooks/            # EDA, eksperymenty i trening
├── results/              # CSV z wynikami ewaluacji
├── scripts/              # pobieranie portretów
├── src/                  # logika domenowa i modele
├── tests/                # testy jednostkowe i integracyjne
├── docs/                 # dokumentacja
├── requirements.txt
└── README.md
```

Notebooki: `analysis.ipynb`, `pick_predictor.ipynb`, `ban_predictor.ipynb` oraz `draft_intent_predictor.ipynb`. Aby odtwarzać eksperymenty, należy zapewnić dane wejściowe (w szczególności `data/matches.csv`), uruchomić najpierw przygotowanie danych w notebooku analitycznym, a następnie notebooki modeli, zachowując ich kolejność zależności.

## Testy

```bash
python -m pytest tests/ -v
```

W trakcie rozwoju projektu potwierdzono poprawne przejście 341 testów. Testy obejmują m.in. kolejność draftu, niedostępność bohaterów, cofanie ruchów, zgodność planów, przypisywanie pozycji, predykcje, silniki rekomendacji i porównywanie kompozycji. Część testów integracyjnych wymaga zapisanych modeli oraz `data/processed/prepared_datasets.joblib`.

Testy oprogramowania nie stanowią dowodu skuteczności strategicznej rekomendacji.

## Ograniczenia i dalszy rozwój

- Dane pochodzą z profesjonalnych rozgrywek, a nie z typowych meczów rankingowych.
- Brak danych o umiejętnościach graczy, przebiegu meczu i komunikacji drużyny.
- Zmiany patchy i mety wpływają na rozkłady wyborów.
- Historyczne synergie i countery są zależnościami statystycznymi, nie dowodem przyczynowym ani analizą wyłącznie bezpośrednich pojedynków na linii.
- Scenariusze hipotetyczne mogą wykraczać poza rozkład stanów treningowych. Średnia z kilku scenariuszy nie jest przedziałem ufności ani skalibrowaną prognozą zwycięstwa.
- Rekomendacje wymagają niezależnej oceny strategicznej; projekt nie wykazuje jeszcze rzeczywistej poprawy wyników graczy.

Możliwe rozszerzenia: walidacja rekomendacji przez ekspertów, uwzględnienie bieżących patchy, statystyk graczy i danych z pierwszych minut meczu.

## Źródła i prawa do zasobów

- Dane meczowe: Oracle's Elixir (https://oracleselixir.com/).
- Portrety bohaterów: Riot Games Data Dragon (https://developer.riotgames.com/docs/lol).
- Przed publicznym rozpowszechnianiem danych, grafik lub ich pochodnych należy zweryfikować obowiązujące warunki ich wykorzystania. Sam kod projektu nie nadaje licencji na zasoby osób trzecich.

LoL Draft Assistant jest niezależnym projektem edukacyjnym i nie jest oficjalnym produktem Riot Games.
