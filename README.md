# Fogyasztás elemző és előrejelző szoftver

NJE Haladó programozás gyakorlati beadandó - valós okoskonnektor-mérések tárolása, tisztítása, gépi tanulás alapú elemzése és interaktív vizualizációja Pythonban (Python 3.13 + SQLite + scikit-learn + Plotly + Streamlit).

## Feladatkiosztás

- **Kiss Ádám**
  - Adatbeolvasás (`src/data_loader.py`), SQLite adatbázis-kezelés (`src/database.py`)
  - Interaktív Streamlit dashboard (`app.py`)
- **Nagy Viktor**
  - Adattisztítás és feature engineering (`src/preprocessing.py`)
  - Gépi tanulási modellek implementálása (`src/ml_models.py`)
  - Interaktív Plotly adatvizualizáció (`src/visualizer.py`)

---

## A probléma és az adatforrás

A projekt megvalósításához egy Tapo P110 típusú okoskonnektor adatait használtuk fel.
Az okoskonnektor exportfunkciója két régi formátumú Excel (`.xls`) fájlt állít elő, amelyeknek az első oszlopneve exportonként dinamikusan változik, a nagy felbontású (5 perces) mérések pedig csak ~24 órára visszamenőleg érhetők el. A projekt célja ezeknek a rendszeres exportoknak a duplikációmentes összegyűjtése egy lokális SQLite adatbázisba, a fogyasztási szokások és csúcsterhelések feltárása, az anomáliák azonosítása, valamint a rövid távú fogyasztás előrejelzése.

### Nyers exportok (`data/raw/<YYYY-MM-DD>/`) és SQLite táblák (`data/energy.db`)

| Forrásfájl | Munkalap | SQLite tábla | Értékoszlop | Jelenlegi adatok (`data/energy.db`) |
| :--- | :--- | :--- | :--- | :--- |
| `Power.xls` | `Day` | `power_5min` | `power_w` (W, `INTEGER`) | 1 639 rekord (`2026-11-20` – `2026-12-01`) |
| `Power.xls` | `Week` | `power_hourly` | `power_w` (W, `INTEGER`) | 378 rekord (`2026-11-15` – `2026-12-01`) |
| `Energy Usage.xls` | `Day` | `energy_hourly` | `energy_kwh` (kWh, `REAL`) | 385 rekord (`2026-11-15` – `2026-12-01`) |
| `Energy Usage.xls` | `Month` | `energy_daily` | `energy_kwh` (kWh, `REAL`) | 92 rekord (`2026-09-01` – `2026-12-01`) |
| `Energy Usage.xls` | `Year` | `energy_monthly` | `energy_kwh` (kWh, `REAL`) | 13 nyers / 5 aktív hónap (`2026-08` – `2026-12`) |

Minden táblában az ISO 8601 formátumú `timestamp` az elsődleges kulcs (`PRIMARY KEY`), a betöltés pedig `INSERT OR REPLACE` (upsert) logikával történik, így az átfedő napi exportok nem okoznak duplikációt.

---

## Projekt felépítése

```text
Fogyasztas-ml/
├── .gitignore
├── AGENTS.md
├── AI_USAGE.md
├── README.md
├── app.py                      # Streamlit webes dashboard (belépési pont)
├── requirements.txt
├── data/
│   ├── energy.db               # Lokális SQLite adatbázis (5 tábla)
│   └── raw/<YYYY-MM-DD>/       # Nyers Power.xls és Energy Usage.xls exportok
├── képek/                      # Exportált elemzési és ML grafikonok (.png)
├── src/
│   ├── data_loader.py          # ExcelLoader (.xls beolvasás, normalizálás, újratöltés)
│   ├── database.py             # TableSpec séma és EnergyDatabase osztály
│   ├── ml_models.py            # K-Means, Isolation Forest, RF/GB idősoros előrejelzés
│   ├── preprocessing.py        # Tisztítás, interpoláció, feature engineering, költség, csúcsok
│   └── visualizer.py           # Streamlit-független, interaktív Plotly grafikonok
└── tests/
    ├── demo_full_pipeline.py   # Teljes pipeline end-to-end demó és HTML riport
    ├── test_ml_models.py       # ML egység- és integrációs tesztek + konzol riport
    ├── test_preprocessing.py   # Előfeldolgozási egység- és integrációs tesztek
    ├── test_visualizer.py      # Vizualizációs és architektúra-tesztek
    └── visualizer_examples.py  # Korábbi Matplotlib/Seaborn előnézeti szkript
```

---

## Telepítés és futtatás

### Előfeltételek
- Python **3.13+** (fejlesztői környezet: Python 3.13.5)

### 1. Virtuális környezet létrehozása és csomagok telepítése

Windows (PowerShell):
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Streamlit dashboard indítása

```powershell
py -m streamlit run app.py
```

A felületen elérhető főbb funkciók:
- **Oldalsáv:** új `Power.xls` / `Energy Usage.xls` exportok feltöltése dátummappába és adatbázisba, teljes `data/raw/` újratöltés, Ft/kWh egységár beállítása, dátumszűrés, valamint ML hiperparaméterek (`n_clusters`, `contamination`, előrejelző modell).
- **Felső KPI kártyák:** időszaki összfogyasztás (kWh), napi átlagfogyasztás, csúcsteljesítmény (W), becsült költség (Ft).
- **4 elemző fül:** *Áttekintés & Mintázatok*, *Csúcsterhelés & Anomáliák*, *Klaszterezés*, *Előrejelzés*.

---

## Adatelőkészítés (`src/preprocessing.py`)

A `prepare_table()` pipeline egységesen készíti elő az adatbázisból lekérdezett idősorokat:
- **Idősor-tisztítás:** időbélyeg-konverzió, időrendbe rendezés, duplikált időbélyegek eltávolítása, opcionális fix időrácsra igazítás (`freq`) és időalapú interpoláció (`method="time"`).
- **Inaktív kezdeti időszak levágása:** az `energy_monthly` tábla elején szereplő `0.0` kWh-s (használat előtti) hónapok eltávolítása (`trim_leading_zeros`).
- **Időbeli jellemzők:** `day_of_week`, `is_weekend`, valamint al-napi tábláknál `hour` és `napszak` (*éjszaka*: 22–05, *reggel*: 06–09, *nappal*: 10–17, *este*: 18–21).
- **Mozgóátlagok:** táblához illesztett ablakokkal (`1h`/`3h`, `3h`/`24h`, `7D`), opcionális `shift=1` eltolással az adatszivárgás (data leakage) elkerülésére.
- **Költség és csúcsterhelés:** paraméterezhető Ft/kWh alapú becsült költség (`estimated_cost_ft`), Top N csúcs (`get_top_peaks`) és napi maximumok (`get_daily_peaks`).

---

## Feltáró adatelemzés és főbb eredmények

A `data/energy.db` teljes adathalmazán (`36 Ft/kWh` lakossági egységárral számolva):

- **Napi fogyasztás (`2026-09-01` – `2026-12-01`, 92 nap):** összesen **218,75 kWh** (~**7 875 Ft**), napi átlag **2,38 kWh**, napi maximum **4,24 kWh**.
- **Havi bontás (teljes aktív hónapok):**
  - 2026\. augusztus: **78,98 kWh** (~2 843 Ft)
  - 2026\. szeptember: **76,54 kWh** (~2 755 Ft)
  - 2026\. október: **64,37 kWh** (~2 317 Ft)
  - 2026\. november: **77,84 kWh** (~2 802 Ft)
- **Csúcsteljesítmény (`power_5min`):** **398 W** (`2026-11-27 14:10`), a top 5 érték 371–398 W között alakult.
- **Napszakos mintázat (`energy_hourly`):** az átlagos órás fogyasztás **este (0,240 kWh/óra)** a legmagasabb, ezt követi az **éjszaka (0,121 kWh/óra)** és a **nappal (0,104 kWh/óra)**, míg **reggel (0,027 kWh/óra)** a legalacsonyabb — ez tipikus lakossági/asztali munkaállomás-használati profilt tükröz.

---

## Gépi tanulási modellek és kiértékelés (`src/ml_models.py`)

### 1. Fogyasztási profilok klaszterezése (K-Means)
- **Módszer:** `StandardScaler` skálázás + `KMeans` (`random_state=42`) a fogyasztási oszlop (`energy_kwh`) alapján, IQR-alapú outlier-elkülönítéssel (`mark_outliers=True`, `iqr_factor=1.5`, külön *kiugró* csoport), hogy a szélsőséges pontok ne torzítsák a klaszterközéppontokat. A klaszterek az átlagos fogyasztás szerint növekvő sorrendben kapnak értelmezhető címkéket (*alacsony*, *átlagos*, *magas*).
- **Eredmények (`n_clusters=3`):**

| Adatsor | Felhasznált jellemzők | Silhouette score | Klaszterek (darabszám, átlag) |
| :--- | :--- | :---: | :--- |
| `energy_daily` | `energy_kwh` | **0,549** | alacsony: 17 nap (1,06 kWh) · átlagos: 45 nap (2,20 kWh) · magas: 30 nap (3,40 kWh) |
| `energy_hourly` | `energy_kwh` | **0,843** | alacsony: 217 óra (0,030 kWh) · átlagos: 87 óra (0,172 kWh) · magas: 81 óra (0,301 kWh) |

**Értelmezés:** A 0,55 (napi) és **0,84** (órás) Silhouette-értékek élesen, átfedésmentesen elkülönülő terhelési rezsimeket jeleznek. Órás bontásban tisztán elválnak a készenléti/router (~0,03 kWh), normál aktív (~0,17 kWh) és intenzív terhelési (~0,30 kWh) időszakok; napi bontásban pedig az alacsony (~1,06 kWh), átlagos (~2,20 kWh) és magas (~3,40 kWh) fogyasztású napok. A jelenlegi adathalmazban az `1,5 × IQR` küszöb mellett nem akadt szélsőséges outlier, de extrém mérési érték esetén a modell automatikusan külön *kiugró* csoportként jelöli azt.

### 2. Anomáliadetektálás (Isolation Forest)
- **Módszer:** `StandardScaler` + `IsolationForest` (`contamination=0.05`, `random_state=42`), jellemzők: célváltozó, `hour`, `is_weekend`.
- **Eredmények:**
  - `power_5min`: **82 / 1 639** szokatlan mérési pont; a legkiugróbbak a `2026-11-27 14:05–14:15` közötti csúcsterhelések (**384–398 W**).
  - `energy_hourly`: **20 / 385** anomália; a modell nemcsak a nagy abszolút értékeket, hanem az **időponthoz képest szokatlan** terheléseket is kiszűri (pl. késő éjszakai csúcsok: `2026-11-29 00:00` — **0,332 kWh**, `2026-11-22 02:00` — **0,312 kWh**).

### 3. Rövid távú előrejelzés és modell-összehasonlítás
- **Módszer:** Szigorúan időrendi **80/20 train/test szétválasztás** (keverés nélkül, az adatszivárgás kizárására). Jellemzők: naptári (`day_of_week`, `is_weekend`, al-napi adatoknál `hour`) és késleltetett (lag) értékek (napi: `1, 2, 7`; órás: `1, 2, 24`). A jövőbeli horizontot a teljes adatsoron újratanított modell rekurzívan jelzi előre, negatív értékek levágásával (`>= 0`).
- **Összehasonlítás (`RandomForestRegressor` vs. `GradientBoostingRegressor`):**

| Adatsor | Horizont | Teszt minták | Modell | MAE (kWh) | RMSE (kWh) |
| :--- | :--- | :---: | :--- | :---: | :---: |
| `energy_daily` | 7 nap | 17 nap | Random Forest | 0,8131 | **1,0226** |
| `energy_daily` | 7 nap | 17 nap | Gradient Boosting | **0,7664** | 1,0281 |
| `energy_hourly` | 24 óra | 72 óra | Random Forest | **0,0364** | **0,0543** |
| `energy_hourly` | 24 óra | 72 óra | Gradient Boosting | 0,0387 | 0,0589 |

**Értelmezés:**
- **Órás előrejelzésnél** mindkét modell pontosan követi az erős napi periodicitást (`lag_24` + `hour`), a Random Forest enyhén alacsonyabb hibát ér el (MAE = 0,0364 kWh).
- **Napi szinten** viszonylag kevés (~92 nap) történeti adat áll rendelkezésre, és az egyedi, külső tényezőktől (pl. itthonlét/távollét) függő kiugrások miatt a hiba magasabb (~0,77–0,81 kWh MAE). Itt a Gradient Boosting alacsonyabb MAE-t, míg a Random Forest némileg stabilabb RMSE-t mutat. További pontosságnövelést jelenthet hosszabb adatsor és kontextuális jellemzők (pl. munkanap/szabadság) bevonása.

---

## MI-eszközök használata

A fejlesztés és tervezés során használt generatív MI-eszközök, promptok és ellenőrzési lépések részletes dokumentációja az [AI_USAGE.md](./AI_USAGE.md) fájlban található.
