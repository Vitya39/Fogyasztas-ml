# Használt AI eszközök
Google Gemini, Google Antigravity Agent Platform

## Projekttervezés
- Prompt:
```text
6. Energiafogyasztás elemzése

Háztartási vagy épületenergia-fogyasztási adatok vizsgálata.

Lehetséges feladatok:
    napi és heti mintázatok,
    csúcsterhelések azonosítása,
    klaszterezés,
    fogyasztás előrejelzése,
    anomáliák felismerése.

Követelmények
A projekt:
    Python nyelven készüljön;
    használjon több, a tantárgy során megismert programozási elemet;
    legyen megfelelően strukturált és dokumentált;
    legyen reprodukálható és futtatható;
    tartalmazzon érdemi saját munkát.

Kétfős projekt esetén a projekt összetettségének tükröznie kell a két hallgató munkáját. Mindkét hallgatónak ismernie kell a teljes projekt működését.

Az értékelés fő szempontjai:

Szakmai tartalom és probléma összetettsége
Megoldás minősége
GitHub és folyamatos munka
Dokumentáció
ML-tartalom vagy technikai összetettség
Prezentáció és demonstráció
A projekt megértése és a kérdések megválaszolása

Egy python projektet szeretnék csinálni a követelményeknek megfelelően. Ez az energiafogyasztás-elemző érdekelne, mert az okoskonnektoromból ki tudom exportálni az óránkénti fogyasztást és 5 percenként felvett teljesítményt. mit lehetne egy ilyen programban megvalósítani?
```
- Válasz:
```
Egy saját okoskonnektorból származó, valós adatszettre épülő projekt tökéletes választás, mivel garantálja az érdemi saját munkát, és a valós adatok (zaj, hiányzó értékek) kezelése jelentősen növeli a szakmai értéket. A kétféle felbontású (órás és 5 perces) adat bőséges teret ad a gépi tanulási (ML) és adatelemzési feladatoknak.

Íme egy átfogó koncepció, amely lefedi a tantárgyi követelményeket, és modulárisan felépíthető (akár egy-, akár kétfős projektként):

### 1. Adatfeldolgozás és tisztítás (Data Preprocessing)

Ez a projekt alapja, amely megmutatja a programozási rutint.

* **Fájlbeolvasás:** A CSV/JSON exportok automatikus beolvasása `pandas` segítségével.
* **Idősoros (Time-series) indexelés:** Az adatok időbélyeg (timestamp) alapú indexelése, időzónák és téli-nyári időszámítás kezelése.
* **Adattisztítás:** Hiányzó adatok (NaN) interpolációja, kiugró mérési hibák szűrése.
* **Resampling:** Az 5 perces teljesítményadatok (W) és az órás fogyasztás (Wh/kWh) szinkronizálása, aggregálása (pl. napi összfogyasztás számítása az órás adatokból).

### 2. Feltáró adatelemzés és Vizualizáció (EDA)

A napi és heti mintázatok, valamint csúcsterhelések azonosítása.

* **Napi/heti profilok:** Átlagos napi fogyasztási görbe rajzolása (mikor vannak a csúcsok? reggel, este?).
* **Hőtérkép (Heatmap):** Az X tengelyen a nap órái, az Y tengelyen a hét napjai szerepelnek, a szín pedig a fogyasztást mutatja. Ezen azonnal látszanak a szokások.
* **Interaktív grafikonok:** `Plotly` vagy `Bokeh` használata, hogy a demonstráció során bele lehessen nagyítani a csúcsokba.

### 3. Gépi tanulás és Modellezés (ML tartalom)

Ez a rész biztosítja a magas pontszámot a "Szakmai tartalom" és "ML-tartalom" kategóriákban. Válassz ki 2-3 funkciót az alábbiak közül:

* **Klaszterezés (K-Means vagy DBSCAN):** Csoportosítsd a napokat a fogyasztási profiljuk alapján! A modell magától jöjjön rá, hogy melyek a tipikus "otthon töltött", "munkanapi" vagy "nyaralás/távollét" alatti napok, címkézés nélkül.
* **Anomáliakeresés (Isolation Forest):** Keresd meg az 5 perces adatokban azokat a pontokat, amelyek nem illenek a mintába (pl. éjjel bekapcsolva felejtett fogyasztó, váratlanul magas és hosszan tartó áramfelvétel).
* **Előrejelzés (Forecasting):** Használj egy modellt (pl. `Prophet`, `ARIMA` vagy `Random Forest` regresszor), hogy az eddigi adatok alapján megjósold a holnapi napi vagy a következő órák fogyasztását. Ehhez bevonhatsz külső adatot is (pl. egy ingyenes időjárás API-ról letöltött hőmérsékletet), ami tovább növeli a komplexitást.

### 4. Szoftverarchitektúra és Dokumentáció

A "megfelelően strukturált", "reprodukálható" és "GitHub" követelmények kipipálásához az alábbi struktúrát érdemes követni:

* **Struktúra:** Ne egyetlen gigantikus Jupyter Notebook legyen az egész. Írj külön modulokat:
* `data_loader.py`: beolvasás és tisztítás
* `analyzer.py`: statisztikák és ML modellek
* `visualizer.py`: grafikonok generálása
* `main.py`: a belépési pont, ami összefogja a programot


* **Környezet:** Készíts egy `requirements.txt` fájlt a függőségekkel (pandas, scikit-learn stb.), hogy a tanár 1 paranccsal futtatni tudja.
* **Dokumentáció:** Minden függvényhez írj *Docstringet*. A GitHub repóba készíts egy profi `README.md`-t, ami leírja, hogyan kell elindítani a kódot, és mik a főbb eredmények.

### 5. Extra tipp a demonstrációhoz: Dashboard

Ha a parancssori kimenet helyett egy webes felületet építesz a **Streamlit** (vagy Dash) könyvtárral, az óriásit dob a prezentáción. A Streamlit-tel nagyon könnyen, tiszta Python kóddal tudsz a szkriptedből egy interaktív weblapot csinálni, ahol a tanár gombokkal állíthatja az elemzett időszakot, és élőben láthatja a klasztereket vagy az anomáliákat.
```

Ez alapján modulokra osztottuk szét a projektet, és generáltunk minden modulhoz kontextust az agent-nek.

```markdown
# Kontextus: Okoskonnektor Energiafogyasztás-elemző Projekt

Egy egyetemi Python projektet fogunk közösen felépíteni, amely okoskonnektorból exportált energiafogyasztási és teljesítményadatokat tárol, elemez és gépi tanulással (ML) vizsgál.

## Technológiai stack és minőségi elvárások
- **Nyelv:** Python 3.10+ (PEP8, type hintek, docstringek minden függvényhez).
- **Könyvtárak:** `pandas`, `xlrd` (régi `.xls` fájlokhoz), `sqlite3`, `scikit-learn`, `plotly`, `streamlit`, `pytest`.
- **Architektúra:** Szigorú rétegződés (adatbeolvasás, adatbázis, előfeldolgozás, ML, vizualizáció, UI külön modulokban a `src/` mappában, a belépési pont az `app.py`).

## Mappaszerkezet
- `data/raw/` (nyers `.xls` exportok) és `data/energy.db` (SQLite adatbázis)
- `src/` (`data_loader.py`, `database.py`, `preprocessing.py`, `ml_models.py`, `visualizer.py`)
- `tests/` (`pytest` tesztek)
- `app.py`, `requirements.txt`, `README.md`, `.gitignore`

**FONTOS:** Most még **NE írj kódot** és ne hozz létre fájlokat! Csak nyugtázd a kontextust, és jelezd, ha készen állsz az első komponens (Adatbeolvasás és Adatbázis) részletezésére.
```

```markdown
# Komponens kontextus: Adatbeolvasás (`src/data_loader.py`) és Adatbázis (`src/database.py`)

## Bemeneti adatok (`data/raw/`)
Két régi formátumú `.xls` fájl érkezik napi/rendszeres exportból:
1. **`Power.xls`**:
   - `Day` munkalap: 5 perces teljesítményadatok (~24 óra), oszlopok: `[dinamikus időintervallum]`, `Power(W)` (int).
   - `Week` munkalap: órás teljesítményadatok (~7 nap), oszlopok: `[dinamikus időintervallum]`, `Power(W)` (int).
2. **`Energy Usage.xls`**:
   - `Day` munkalap: órás fogyasztás (~7 nap), oszlopok: `[dinamikus időintervallum]`, `Energy Usage(kWh)` (float).
   - `Month` munkalap: napi fogyasztás (több hónap), oszlopok: `[dinamikus időintervallum]`, `Energy Usage(kWh)` (float).
   - `Year` munkalap: havi fogyasztás (12 hónap, elején `0.0` inaktív hónapokkal), oszlopok: `[dinamikus időintervallum]`, `Energy Usage(kWh)` (float).

## Követelmények
- Az első oszlop neve minden exportnál változik, ezért pozíció alapján (0. index) kell `timestamp` névre átnevezni és `datetime`-má alakítani.
- Mivel a `Power.xls` csak 24 órányi 5 perces adatot tartalmaz, a napi exportokat egy lokális SQLite adatbázisban (`data/energy.db`) gyűjtjük össze.
- 5 külön tábla: `power_5min`, `power_hourly`, `energy_hourly`, `energy_daily`, `energy_monthly`.
- Minden táblában a `timestamp` (ISO 8601 string) a `PRIMARY KEY`.
- **Upsert (`INSERT OR REPLACE`)** logika szükséges, hogy az átfedő napi exportok ne okozzanak duplikációt. A mentő függvény adja vissza az újonnan beszúrt/frissített rekordok számát.

**FONTOS:** Még **NE írj kódot**! Csak vázold fel a `data_loader.py` és a `database.py` javasolt osztályait/függvény-szignatúráit és az adatbázis-sémát.
```
```markdown
# Komponens kontextus: Előfeldolgozás (`src/preprocessing.py`)

Ez a modul az SQLite adatbázisból lekérdezett DataFrame-eket készíti elő az elemzéshez és a gépi tanuláshoz.

## Követelmények
- **Tisztítás:** Hiányzó értékek kezelése (idősoros interpoláció), duplikátumok szűrése, valamint a havi adatok (`energy_monthly`) elején lévő `0.0` (használat előtti) értékek levágása.
- **Feature Engineering:** Időalapú jellemzők kinyerése: `hour`, `day_of_week`, `is_weekend`, napszak (`napszak`: éjszaka/reggel/nappal/este), mozgóátlagok (pl. 3 órás vagy 7 napos rolling mean).
- **Költségszámítás:** Fogyasztási adatok (kWh) alapján becsült költség számítása paraméterezhető Ft/kWh egységárral.
- **Csúcsterhelés (Peak load) kinyerése:** Top N legnagyobb teljesítményű/fogyasztású időpont és napi maximumok azonosítása.

**FONTOS:** Még **NE írj kódot**! Csak tervezd meg a `preprocessing.py` függvényeit, bemeneti/kimeneti típusait, és ellenőrizd, hogy illeszkednek-e az előző komponenshez.
```

```markdown
# Komponens kontextus: Gépi tanulás (`src/ml_models.py`)

A modul `scikit-learn` alapú modelleket valósít meg a megtisztított, feature-ökkel bővített adatokon.

## Követelmények
1. **Klaszterezés (K-Means):**
   - Napi fogyasztási adatok (`energy_daily`) vagy órás profilok csoportosítása (pl. alacsony, átlagos, magas terhelésű napok).
   - Paraméterezhető klaszterszám (`n_clusters`), plusz Silhouette score számítása a klaszterezés minőségének mérésére.
2. **Anomáliadetektálás (Isolation Forest):**
   - Kiugró, szokatlan teljesítményfelvételek keresése az 5 perces (`power_5min`) és órás (`energy_hourly`) adatokon.
   - Paraméterezhető `contamination` érték; a kimenet jelölje meg az anomália pontokat és az anomália pontszámot.
3. **Előrejelzés (Forecasting):**
   - Rövid távú előrejelzés (pl. következő 7 nap a napi adatokból vagy 24 óra az órás adatokból) `RandomForestRegressor` vagy `GradientBoostingRegressor` segítségével.
   - Lag feature-ök és naptári jellemzők használata, train/test split időrendben (nem véletlenszerűen!), és kiértékelési metrikák (MAE, RMSE) visszaadása.

**FONTOS:** Még **NE írj kódot**! Csak mutasd be a javasolt ML pipeline-t, a bemeneti/kimeneti adatszerkezeteket, és jelezd, milyen szélsőséges eseteket (pl. túl kevés adat az adatbázisban) kell kezelni.
```

```markdown
# Komponens kontextus: Vizualizáció (`src/visualizer.py`)

A modul interaktív `plotly` grafikonokat (`plotly.graph_objects.Figure`) generál, amelyeket a Streamlit felület jelenít meg. A modul ne tartalmazzon Streamlit hívásokat!

## Követelmények
- **Idősoros grafikonok:** 5 perces teljesítmény, órás/napi/havi fogyasztás megjelenítése mozgóátlaggal.
- **Hőtérkép (Heatmap):** A nap órái (X tengely) vs. a hét napjai (Y tengely), a szín pedig az átlagos fogyasztást/teljesítményt mutatja.
- **Csúcsterhelések és Anomáliák:** Az idősoros görbén piros/kiemelt pontokkal jelölve az Isolation Forest által talált anomáliák és a top csúcsterhelések.
- **Klaszterek vizualizációja:** A klaszterezett napok/profilok színkódolt ábrázolása.
- **Előrejelzés grafikon:** Valós adatok + teszt időszak predikciója + jövőbeli előrejelzés egy közös grafikonon.

**FONTOS:** Még **NE írj kódot**! Csak sorold fel a `visualizer.py` függvény-szignatúráit és a hozzájuk tartozó grafikon-típusokat.
```

```markdown
# Komponens kontextus: UI (`app.py`) és Tesztek (`tests/`)

## Streamlit Dashboard (`app.py`)
- **Oldalsáv (Sidebar):**
  - "Új export importálása adatbázisba" fájlfeltöltő (`Power.xls`, `Energy Usage.xls`), amely feltöltéskor az SQLite adatbázisba menti az adatokat és kiírja, hány új rekord került be.
  - Első induláskor, ha az adatbázis üres, automatikusan töltse be a `data/raw/` mappában lévő fájlokat.
  - Interaktív vezérlők: Ft/kWh egységár csúszka, dátumszűrő, ML hiperparaméterek (`n_clusters`, `contamination`).
- **Főoldal:**
  - Felső KPI kártyák (összfogyasztás, napi átlag, csúcsteljesítmény, becsült költség).
  - 4 fül (Tabs): *Áttekintés & Mintázatok*, *Csúcsterhelés & Anomáliák*, *Klaszterezés*, *Előrejelzés*.

## Tesztelés (`tests/`)
- `pytest` egységtesztek: dinamikus `.xls` beolvasás ellenőrzése, SQLite duplikációmentes (upsert) importálás tesztelése, feature engineering és ML modul alapvető futásának ellenőrzése.

**FONTOS:** Még **NE írj kódot**! Most, hogy minden komponens kontextusát ismered, készíts egy rövid, lépésről lépésre haladó implementációs ütemtervet, és kérdezd meg, melyik komponens kódolásával kezdjük.
```

## Tesztelés
A `tests` mappában található teszteket Antigravity-val generáltuk.

## AGENTS.md
Az Antigravity agentek konfigurálásához az [AGENTS.md](./AGENTS.md) fájlt használtuk fel.
