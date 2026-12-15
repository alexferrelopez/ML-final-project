# Alerta d'incendi gran: predicció en el moment de l'avís

Projecte final de Machine Learning (La Salle - URL).

Quan entra l'avís d'un incendi forestal a Catalunya, estimem la **probabilitat que superi
1 hectàrea** de superfície forestal. Fem servir la meteorologia de l'estació més propera,
l'índex de risc FWI, la sequera dels dies anteriors i les característiques del municipi.
L'objectiu és ajudar a decidir quants recursos s'hi envien d'entrada.

L'1 ha és el llindar que fa servir l'estadística oficial (EGIF) per separar un **conat**
(< 1 ha) d'un **incendi**. Només l'11 % dels avisos acaben sent incendis, però cremen el 98 % de
la superfície.

## Dades (totes obertes, es baixen amb `01_download_data.py`)

| Font | Què hi ha | Enllaç |
|---|---|---|
| Incendis forestals 2011-2024 (DACC / Bombers) | Data, comarca, municipi i hectàrees de 7.545 incendis | [bks7-dkfd](https://analisi.transparenciacatalunya.cat/d/bks7-dkfd) |
| Dades meteorològiques diàries XEMA (Meteocat) | Temperatura, humitat, pluja, vent i evapotranspiració per estació | [7bvh-jvq2](https://analisi.transparenciacatalunya.cat/d/7bvh-jvq2) |
| Metadades de les estacions XEMA | Comarca i coordenades de cada estació | [yqwd-vj5e](https://analisi.transparenciacatalunya.cat/d/yqwd-vj5e) |
| Caps de municipi georeferenciats | Latitud i longitud de cada municipi | [wpyq-we8x](https://analisi.transparenciacatalunya.cat/d/wpyq-we8x) |
| Situació geogràfica dels ens locals | Altitud, superfície, orografia i població de cada municipi | [ehvx-5ty7](https://analisi.transparenciacatalunya.cat/d/ehvx-5ty7) |
| Equipaments de Catalunya (Parcs de Bombers) | Coordenades de 144 parcs de bombers | [8gmd-gz7i](https://analisi.transparenciacatalunya.cat/d/8gmd-gz7i) |
| Històric EGIF 1995-2010 (opcional local) | Priors estructurals per municipi estrictament previs a 2011 | `data/raw/egif_pif_1968_2023.csv.gz` |

## Com executar-ho

```bash
pip install -r requirements.txt
cd src
python 01_download_data.py        # ~2 min, baixa les dades a data/raw
python 02_build_dataset.py        # uneix incendis + meteo (comarca i estació propera) + FWI + municipi
python 03_eda.py                  # anàlisi exploratòria -> figures/01-07
python 04_seleccio_variables.py   # ~4 min, conjunts de variables i ablació de la comarca -> figura 17
python 05_train_models.py         # ~2 min, 4 models + 2 baselines, llindar, bootstrap -> figures 08-10, 18, 20
python 06_calibracio.py           # ~2 min, calibració de probabilitats -> figura 19
python 07_interpret.py            # ~2 min, interpretació i anàlisi d'errors -> figures 11-14, 21
python 08_clustering_comarques.py # (no supervisat) tipologies de comarques -> figures 15-16
python 09_variant_10ha.py         # ~1 min, variant amb objectiu >= 10 ha -> figura 22
cd ..
streamlit run src/app.py          # demo del producte al navegador
```

Tots els scripts fan servir `random_state=42`, de manera que cada membre del grup ha d'obtenir
exactament els mateixos números. La sortida de text de cada pas queda a `models/log_*.txt`.

Cadascú ha de fer córrer el pipeline al seu ordinador, en lloc de copiar els fitxers `.joblib`,
perquè els models guardats depenen de la versió de scikit-learn.

## Estructura

```
src/config.py         rutes, IDs dels datasets, llindars (1 ha i 10 ha), recall mínim i anys de train/test
src/features.py       blocs de variables candidates, preprocessament i baseline "regla del 30"
src/fwi.py            càlcul de l'índex FWI canadenc (Van Wagner, 1987)
src/modelatge.py      models, mètriques, llindars i bootstrap aparellat (comuns a 05 i 09)
src/01..09_*.py       pipeline, en ordre
src/app.py            demo amb Streamlit
data/raw, data/processed, figures/, models/
```

## Metodologia (els 6 punts de l'enunciat)

1. **Problema.** Classificació binària desbalancejada (11 % de positius). Un fals negatiu és
   un incendi gran atacat amb pocs recursos; un fals positiu vol dir mobilitzar-ne de més.

2. **Anàlisi del dataset** (`03_eda.py`).
   - La distribució de les hectàrees és molt asimètrica: mediana de 0,05 ha i màxim de 8.730 ha.
   - Estacionalitat: el pic d'incendis és a l'estiu, però febrer i març tenen tanta proporció
     d'incendis grans com el juny.
   - Valors que falten: el Moianès no té estació, i hi ha dies sense dades. En aquests casos es
     fa servir la mitjana de la província (0,7 % dels incendis).
   - Tots els incendis tenen una estació XEMA amb dades a menys de 25 km. La distància mediana
     és de 4,9 km.
   - Hi ha 100 files duplicades, totes conats de menys de 0,15 ha. Es mantenen, perquè no hi ha
     identificador d'incendi.
   - Biaix de registre: al Pirineu (la Val d'Aran, amb un 65 % d'incendis grans) probablement no
     es registren igual els conats petits.

3. **Preprocessament sense data leakage.**
   - Les hectàrees mai no són una variable d'entrada.
   - Les finestres de pluja i de sequera acaben el dia abans de l'incendi.
   - El FWI del dia d només fa servir meteorologia fins al dia d.
   - Separació temporal: train 2011-2021, test 2022-2024.
   - Validació creuada agrupada per any (`GroupKFold`).
   - La imputació, l'escalat i el one-hot es fan dins del `Pipeline`.
   - **Tot es tria amb la validació creuada del train**, mai amb el test: les variables, els
     hiperparàmetres, el model, el llindar i el mètode de calibració.

4. **Models.**
   - Dos baselines: un `DummyClassifier` i la **regla del 30 dels bombers** (T > 30 °C,
     HR < 30 % i vent > 30 km/h).
   - Quatre models: regressió logística, arbre de decisió, Random Forest i Gradient Boosting.
     Els hiperparàmetres s'ajusten amb `GridSearchCV` optimitzant la PR-AUC.
   - **El desbalanceig es tracta sense inventar dades.** `class_weight="balanced"` dona més pes
     als incendis grans reals a l'entrenament, en proporció inversa a la seva freqüència. No es
     generen exemples sintètics: **no fem servir SMOTE**.
   - L'altra eina contra el desbalanceig és l'elecció del llindar de decisió (vegeu el punt 5).

5. **Avaluació.**
   - L'accuracy és enganyosa: dir sempre "conat" ja treu un 89 %.
   - Mètriques que fem servir:
     - PR-AUC, la mètrica principal;
     - ROC-AUC;
     - recall, precisió i % d'alertes amb el llindar escollit;
     - **Brier**, que mesura si les probabilitats són fiables.
   - Per saber si un model és realment millor que un altre fem un **bootstrap aparellat**: es
     remostregen els mateixos incendis per a tots dos models i se'n calcula la diferència de
     PR-AUC amb el seu interval de confiança del 95 %.

6. **Interpretació** (`07_interpret.py`).
   - Permutation importance, comparada entre la regressió logística i el Gradient Boosting.
   - Coeficients de la regressió logística.
   - Dependència parcial.
   - Mapa de temperatura per humitat comparat amb la regla del 30.
   - Anàlisi d'errors.

### Millores de la versió 2

- **Variables noves** (`02_build_dataset.py`, `fwi.py`):
  - La meteo de l'**estació XEMA més propera** al municipi (sufix `_est`), en lloc de la mitjana
    de la comarca.
  - L'**índex FWI canadenc** (FFMC, DMC, DC, ISI i FWI), el que fa servir l'EFFIS. És una
    aproximació amb valors diaris: Tmax, HRmin, vent mitjà i pluja del dia, en lloc de les
    observacions de les 12 h.
  - Variables del municipi: **altitud, densitat de població** (indicador de la interfície
    urbana-forestal) i **coordenades**.
- **Selecció de variables i ablació de la comarca** (`04_seleccio_variables.py`).
  - Es comparen 5 conjunts de variables, amb i sense la comarca, fent servir dos models.
  - Es tria el conjunt **més simple a menys d'un error estàndard del millor**.
- **Llindar operatiu.** En lloc de l'índex de Youden, el llindar és **el més alt que encara
  detecta el 60 % dels incendis grans** a la validació creuada del train (`RECALL_MINIM` a
  `config.py`).
- **Calibració** (`06_calibracio.py`). `CalibratedClassifierCV` amb splits per any precomputats
  i validació creuada niuada.
  - El mètode (sigmoid o isotonic) es tria amb el Brier de les prediccions fora de fold (OOF).
  - L'app mostra la probabilitat calibrada, amb el llindar operatiu traduït a l'escala calibrada.
- **Variant ≥ 10 ha** (`09_variant_10ha.py`, amb `LLINDAR_HA_VARIANT` a `config.py`): el mateix
  procediment amb un objectiu més exigent.

### Millores de la versió 3

- **Qualitat de dades i unions (`01_download_data.py`, `02_build_dataset.py`, `fwi.py`):**
  - **Normalització del vent a 10 m**: incorpora les estacions de 6 m (`1504`/`1513`, abans omeses) i escala el vent de 6 m i 2 m a 10 m amb el perfil potencial ($\alpha = 0,16$).
  - **Unió meteorològica 3D i estació específica de vent**: selecciona l'estació propera penalitzant el desnivell (100 m $\approx$ 1 km), ajusta la temperatura per gradient altitudinal ($-6,5\,^\circ\text{C/km}$) i cerca l'estació més propera amb **vent real** (passa d'un 82,6 % a un **100,0 %** dels incendis amb vent local real) recalculant ISI/FWI.
  - **FWI mediterrani (`fwi.py`)**: factors de durada del dia ajustats a la latitud de Catalunya (~41,5° N).
  - **Variables noves + depuració**: radiació solar global (`1400`), direcció del vent descomposta en component Nord/Tramuntana i Oest/Ponent (`1509`–`1511`), recuperació nocturna (`temp_min`, `hr_max`, `amplitud_termica`), proximitat a 144 Parcs de Bombers (`dist_bombers_km`, `n_bombers_20km`) i priors estructurals EGIF estrictament previs al dataset (1995–2010), eliminant variables redundants/sorolloses (`dist_estacio_km`, `incendis_comarca_7d`, `pluja_7d`, `pluja_30d`, `dies_sense_pluja`, `balanc_hidric_30d`).
- **Validació i modelatge (`modelatge.py`, `04`–`06`, `09`):**
  - Validació creuada **Leave-One-Year-Out** (11 folds, un per any de 2011 a 2021).
  - Nous models: **Regressió logística amb Splines**, **Extra Trees**, **LightGBM**, **CatBoost** i un **Ensemble soft** (LGBM + CatBoost + Extra Trees + Random Forest).
  - **Arbres sense `class_weight="balanced"`**: millora la PR-AUC i la ROC-AUC a la CV i fa que els models ja surtin calibrats de sèrie (Brier de **0,091** a la CV i **0,080–0,081** al test sense necessitar calibració posterior).

### Millores de la versió 4 (branca `v4-egif-row-level`)

- **Unió fila a fila amb l'EGIF (2011–2022, 6.486 incendis; train 2011–2019, test 2020–2022):**
  - Incorpora informació estrictament coneguda en el **moment exacte de l'avís** (zero leakage):
    - **Hora exacta de detecció** (`hora_det`, `hora_sin`, `hora_cos`) i **hores de llum fins a la posta de sol** (`hores_fins_posta`).
    - **Coordenades exactes d'ignició** (`lat_incendi`, `lon_incendi`) en lloc del centre del municipi.
    - **Distància exacta de la ignició al nucli urbà** (`dist_nucli_urba_km`) i al **Parc de Bombers més proper** (`dist_bombers_incendi_km`, `n_bombers_20km_incendi`).
    - **Font de detecció** (`detectat_vigilancia`, `detectat_patrulla`, `detectat_112`).
    - **Emparellament XEMA a les coordenades exactes d'ignició** (amb normalització del vent a 10 m, 100 % vent local real i ajust tèrmic per altitud).
  - **Etiquetes d'anys dinàmiques (`04`, `05`, `06`, `07`, `09` i `app.py`)**: tots els títols de figures, logs i pestanyes de l'app llegeixen automàticament els anys reals de train/test (`2011–2019` / `2020–2022`).

## Resultats

### Comparació directa sobre el mateix split (2011–2019 train LOYO CV / 2020–2022 test, `04_seleccio_variables.py`)

| Conjunt (sense comarca) | Columnes | CV PR-AUC (Spline-LR) | CV PR-AUC (LightGBM) | Test PR-AUC (Spline-LR) | Test PR-AUC (LightGBM) |
|---|---|---|---|---|---|
| A. Meteo comarcal (v1) | 14 | 0,227 | 0,237 | 0,213 | 0,196 |
| E. Estació + FWI + municipi (v2) | 24 | 0,268 | 0,294 | 0,219 | 0,240 |
| F. v3 depurat (radiació, vent dir., Tmin/HRmax) | 24 | 0,275 | 0,294 | 0,213 | 0,244 |
| **I. v4: F + avís EGIF (escollit, 1 EE)** | **34** | **0,293** | **0,321** | **0,250** | **0,276** |

### Models v4 sobre el conjunt I (train 2011–2019 LOYO CV, test 2020–2022, llindar recall ≥ 60 %)

| Model | CV PR-AUC | CV ROC-AUC | Test PR-AUC | Test ROC-AUC | Test Recall | Test Precisió | % alertes | Test Brier |
|---|---|---|---|---|---|---|---|---|
| Baseline Dummy | 0,102 | 0,449 | 0,105 | 0,500 | 0 % | 0 % | 0 % | 0,094 |
| Baseline regla del 30 | 0,154 | 0,614 | 0,144 | 0,612 | 84,6 % | 11,5 % | 77,2 % | 0,281 |
| Regressió logística (Splines) | 0,281 | 0,745 | 0,250 | 0,757 | 60,5 % | 22,4 % | 28,5 % | 0,087 |
| Random Forest | 0,300 | 0,757 | 0,246 | 0,735 | 58,0 % | 22,1 % | 27,6 % | 0,088 |
| Extra Trees | 0,314 | 0,761 | 0,251 | 0,744 | 53,1 % | 21,2 % | 26,4 % | 0,087 |
| CatBoost | 0,315 | 0,761 | 0,247 | 0,753 | 57,4 % | 22,1 % | 27,4 % | 0,088 |
| **LightGBM** | 0,309 | 0,767 | **0,277** | **0,770** | 56,2 % | **24,1 %** | **24,6 %** | **0,086** |
| **Ensemble (escollit per CV)** | **0,320** | **0,768** | 0,259 | 0,757 | 55,6 % | 22,8 % | 25,7 % | 0,087 |

- **Variant ≥ 10 ha (v4):** `CatBoost` arriba a **0,196 CV PR-AUC / 0,850 CV ROC-AUC** i **0,157 Test PR-AUC / 0,792 Test ROC-AUC**, superant el model d'1 ha reutilitzat (0,123).
- Les **7 variables més importants al test** (`07_interpret.py`) són totes noves variables d'avís de la v4 (coordenades exactes, distància al nucli urbà, hora de detecció, hores fins a la posta de sol i distància al Parc de Bombers).

### Evolució completa v1 -> v2 -> v3 -> v4

| Mètrica | v1: LR, meteo comarcal + comarca, Youden (2011–24) | v2: GB (balanced), estació + FWI + municipi, recall ≥ 60 % (2011–24) | v3: CatBoost (unweighted), conjunt F depurat, LOYO CV (2011–24) | v4: Ensemble (LGBM+Cat+ET+RF), conjunt I EGIF, LOYO CV (2011–22)* | v4: LightGBM, conjunt I EGIF (2011–22)* |
|---|---|---|---|---|---|
| **Split train / test** | 2011–21 / 2022–24 | 2011–21 / 2022–24 | 2011–21 / 2022–24 | 2011–19 / 2020–22 | 2011–19 / 2020–22 |
| **Columnes** | 55 | 24 | 24 | 34 | 34 |
| **CV train** PR-AUC | 0,254 | 0,272 | 0,285 | **0,320** | 0,309 |
| **CV train** ROC-AUC | 0,729 | 0,738 | 0,750 | **0,768** | 0,767 |
| **CV train** Recall | 73,3 % | 60,0 % | 60,0 % | 60,1 % | 60,1 % |
| **CV train** Precisió | 19,5 % | 23,5 % | 23,7 % | 25,2 % | **26,5 %** |
| **CV train** F1 | 0,308 | 0,338 | 0,340 | 0,355 | **0,368** |
| **CV train** % alertes | 42,2 % | 28,7 % | 28,5 % | 27,5 % | **26,2 %** |
| **CV train** Brier (sense cal.) | 0,209 | 0,198 (cal: 0,092) | **0,091** | **0,091** | **0,091** |
| **Test** PR-AUC | 0,282 | **0,284** | 0,271 (LGBM: **0,284**) | 0,259 | 0,277 *(v2 mateix split: 0,240)* |
| **Test** ROC-AUC | 0,753 | **0,770** | 0,768 | 0,757 | **0,770** |
| **Test** Recall | 74,4 % | 65,5 % | 64,9 % | 55,6 % | 56,2 % |
| **Test** Precisió | 17,5 % | 23,1 % | 22,6 % (LGBM: 22,8 %) | 22,8 % | **24,1 %** |
| **Test** F1 | 0,283 | **0,342** | 0,335 (LGBM: 0,337) | 0,323 | 0,337 |
| **Test** % alertes | 42,1 % | 28,0 % | 28,4 % | 25,7 % | **24,6 %** |
| **Test** Brier (sense cal.) | 0,205 | 0,199 (cal: **0,080**) | 0,081 (LGBM: **0,080**) | 0,087 | 0,086 *(Dummy: 0,094)* |
| **Variant ≥ 10 ha** CV PR-AUC | — | 0,170 | 0,191 (Ensemble) | **0,196** (CatBoost) | 0,167 |
| **Variant ≥ 10 ha** Test PR-AUC | — | 0,086 | 0,131 (RF/1ha: 0,142) | **0,157** (CatBoost) | 0,111 |

*\*Nota: la v4 avalua sobre 2020–2022 (últims 3 anys disponibles a l'EGIF per a Catalunya). Sobre aquest mateix split 2020–2022, la v2 obté **0,240** de Test PR-AUC (vs **0,277** de la v4 LightGBM, +0,037).*

### Abans i després (v1 vs v2)

| | v1: regressió logística, meteo comarcal + comarca, llindar Youden | v2: Gradient Boosting, estació + FWI + municipi (sense comarca), llindar recall ≥ 60 % | v2 calibrat (sigmoid) |
|---|---|---|---|
| **Test** PR-AUC | 0,282 | 0,284 | 0,284 |
| **Test** ROC-AUC | 0,753 | 0,770 | 0,770 |
| **Test** Recall | 74,4 % | 65,5 % | 65,5 % |
| **Test** Precisió | 17,5 % | **23,1 %** | **23,1 %** |
| **Test** % alertes | 42,1 % | **28,0 %** | **28,0 %** |
| **Test** Brier | 0,205 | 0,199 | **0,080** |
| **CV train** PR-AUC | 0,254 | 0,272 | 0,270 |
| **CV train** ROC-AUC | 0,729 | 0,738 | 0,738 |
| **CV train** Recall | 73,3 % | 60,0 % | 61,1 % |
| **CV train** Precisió | 19,5 % | 23,5 % | 23,3 % |
| **CV train** % alertes | 42,2 % | 28,7 % | 29,5 % |
| **CV train** Brier | 0,209 | 0,198 | 0,092 |

- La CV del model calibrat és una validació creuada niuada.
- Com a referència, el Dummy té un Brier de 0,089 al test.
- El llindar calibrat (14,8 % de probabilitat) és el llindar operatiu passat per la funció de
  calibració. Per això el model calibrat fa exactament les mateixes alertes que el model sense
  calibrar.

Conclusions:

- La **precisió puja de 17,5 % a 23,1 %** i les **alertes baixen de 42 % a 28 %**: un terç menys
  de recursos mobilitzats de més.
- El preu és recall, que passa del 74 % al 65,5 %. Dels incendis de més de 100 ha se'n detecten
  9 de 11 (abans, 10 de 11); dels de més de 10 ha, 30 de 43 (abans, 38 de 43).
- La capacitat d'ordenar els incendis millora poc (la PR-AUC passa de 0,254 a 0,272 a la CV).
  El que sobretot canvia és el **punt d'operació**.
- Les probabilitats **calibrades** són fiables: el Brier passa de 0,199 a 0,080, millor que el
  Dummy (0,089). La probabilitat mitjana predita és 0,115 i la proporció real, 0,099.

### Comparació de models (test 2022-2024, llindar recall ≥ 60 % triat amb la CV)

| Model | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Recall | Precisió | % alertes | Brier |
|---|---|---|---|---|---|---|---|
| Baseline Dummy | 0,106 | 0,50 | 0,099 | 0 % | 0 % | 0 % | 0,089 |
| Baseline regla del 30 | 0,154 | 0,64 | 0,137 | 92 % | 12 % | 77 % | 0,262 |
| Regressió logística | 0,247 | 0,75 | 0,261 | 67 % | 21 % | 31 % | 0,220 |
| Arbre de decisió | 0,216 | 0,74 | 0,223 | 58 % | 22 % | 26 % | 0,203 |
| Random Forest | 0,264 | 0,77 | 0,289 | 64 % | 23 % | 27 % | 0,116 |
| **Gradient Boosting (escollit)** | **0,272** | **0,77** | **0,284** | **65 %** | **23 %** | **28 %** | 0,199 (calibrat: **0,080**) |

La regla del 30 només té 4 nivells de puntuació. Per arribar al 60 % de recall ha d'avisar quan
es compleix 1 sola condició, i això dispara les alertes fins al 77 %.

**Bootstrap aparellat** de la diferència de PR-AUC al test (A − B), amb l'IC del 95 % entre
claudàtors:

| A vs B | Diferència | IC95 | % rèpliques A > B |
|---|---|---|---|
| Regressió logística vs Gradient Boosting | −0,023 | [−0,065, 0,014] | 12 % |
| Regressió logística vs Random Forest | −0,028 | [−0,076, 0,011] | 10 % |
| Regressió logística vs arbre de decisió | +0,038 | [−0,004, 0,079] | 97 % |
| Gradient Boosting vs Random Forest | −0,005 | [−0,039, 0,024] | 35 % |
| Regressió logística vs regla del 30 | +0,124 | [0,077, 0,180] | 100 % |
| Gradient Boosting vs regla del 30 | +0,147 | [0,104, 0,206] | 100 % |

- **Tots els models superen clarament la regla del 30.**
- Entre la regressió logística, el Random Forest i el Gradient Boosting la diferència en PR-AUC
  **no és significativa**: amb 168 incendis grans al test, l'interval fa ±0,04.
- Els models es diferencien en altres coses:
  - **Calibració:** el Random Forest ja surt força calibrat (Brier de 0,116); la regressió
    logística i el Gradient Boosting necessiten calibrar-se.
  - **Interpretabilitat:** els coeficients de la regressió logística.
  - **Què aprenen** (figura 21, correlació de rangs 0,66). La regressió logística recolza en el
    FWI final i el vent mitjà. El Gradient Boosting aprofita l'ISI (la propagació inicial, que
    combina combustible fi i vent) i interaccions espacials no lineals.

### Selecció de variables i ablació de la comarca (CV, mitjana de la regressió logística i el Gradient Boosting)

| Conjunt | Amb comarca | Sense comarca |
|---|---|---|
| A. Meteo comarcal (v1) | 0,260 | 0,213 |
| B. A + FWI comarcal | 0,255 | 0,216 |
| C. Meteo + FWI de l'estació propera | 0,268 | 0,225 |
| D. B + municipi | 0,266 | 0,250 |
| E. C + municipi | **0,276** | **0,264 (escollit)** |

- **Estació propera > mitjana comarcal**: el conjunt C supera el B.
- **El FWI afegit a la meteo comarcal no ajuda la regressió logística.** És redundant amb la
  humitat i amb la pluja acumulada.
- **La comarca es pot substituir per variables físiques.** Sense variables del municipi, treure
  la comarca costa 0,04-0,05 de PR-AUC. Amb l'altitud, la densitat i les coordenades només en
  costa 0,012 a la CV i 0,007 al test, i amb 24 columnes en lloc de 65. Per la regla d'un
  error estàndard ens quedem el model sense comarca.
- La dependència geogràfica no desapareix: la longitud i la latitud són les variables més
  importants. Però ara és contínua i generalitza a municipis amb pocs incendis, en lloc de
  41 categories que poden reflectir com registra cada comarca.

### Variant ≥ 10 ha

- Només hi ha 129 positius al train (2,2 %) i 43 al test.
- El millor model a la CV és el Random Forest (PR-AUC de 0,170), però al test cau a 0,086.
- Altres resultats al test:
  - regressió logística: 0,148;
  - Gradient Boosting: 0,120;
  - **model d'1 ha reutilitzat tal qual: 0,135**;
  - atzar: 0,025.
- Amb tan pocs positius, un model específic no és millor que fer servir el model d'1 ha per
  ordenar el risc (el bootstrap aparellat no troba cap diferència significativa).

## Limitacions i treball futur

- **Falten variables clau:**
  - la resposta dels bombers;
  - el combustible (el mapa de cobertes del sòl);
  - el pendent;
  - la causa de l'incendi.

  Les cobertes del sòl i el pendent necessiten processar capes GIS (el MCSC i el model
  d'elevacions de l'ICGC); queden com a treball futur.
- **FWI aproximat amb dades diàries**, i no amb les observacions de les 12 h. Fa servir els
  factors de durada del dia de la taula original (latitud ~46° N).
- **Estació propera.** Si l'estació més propera no mesura el vent, aquell dia es fa servir el
  vent mitjà de la comarca. Les ratxes locals continuen tenint poc pes.
- **La meteorologia del dia** se suposa coneguda en el moment de l'avís. A la pràctica seria
  la previsió del Meteocat.
- **Població.** La densitat es calcula amb la població de l'últim any publicat (és una
  variable estructural).
- **Biaix de registre.** Les coordenades poden continuar capturant diferències en com es
  registren els conats en cada territori (per exemple, al Pirineu).
- **Mida del test.** Amb 168 incendis grans no es poden distingir diferències de PR-AUC
  inferiors a ~0,04 entre models.
