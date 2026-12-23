# cortex-ltr: Reranking ohne Transformer

Forschungsprototyp. Ordnet einen Kandidatenpool mit 32 Merkmalen und einem gelernten Modell, danach
Auswahl unter einem Byte-Budget. Dazu die Fusion mit `cortex-ben`, kalibrierte Wahrscheinlichkeiten und eine
Online-Anpassung je Brain. Nur Abhängigkeiten aus diesem Workspace, `#![forbid(unsafe_code)]`. Die gehostete API (api.openben.dev) rechnet Ben v1 mit einer Go-Fassung. Ein Grundmodell liegt bei: [Ben v1](#mitgeliefertes-grundmodell-ben-v1).

```rust
let mut corpus = Corpus::new();                       // beim Schreiben
corpus.push(text, UnitMeta { session, user, speaker });

let mut scratch = Scratch::default();                 // einer je Thread
corpus.features(frage, &kandidaten, &mut scratch, &mut x);   // absteigend nach Abrufpunkt
modell.score(&x, &mut punkte);                        // Bilinear oder Model (GBDT)
let wahl = select(&stuecke, &idf, 20_480, CoverParams { alpha: 0.0, beta: 0.0, gamma: 0.5 });
```

| Modul | Inhalt |
|---|---|
| `features` | 32 Merkmale: Lexik, Nähe, Nachbarn und Sitzung, Rolle, Position. Keine Wortliste, keine Sprache fest verdrahtet |
| `bilinear` | `w·z + Σ (a_r·z)(b_r·z)`, Rang 4, 288 Gewichte; ListNet-Verlust, Adam |
| `gbdt` | LambdaMART: Histogramm-Splits, blattweise, 200 Bäume zu 16 Blättern |
| `cascade` | teure Merkmale nur, wenn der billige Durchgang keinen klaren Ersten hat |
| `calibrate` | Punkte werden Wahrscheinlichkeiten in [0, 1]: Platt oder isotonisch, je Punkt oder je Pool |
| `fusion` | 15 Zusatzmerkmale: 5 aus `cortex-ben` auf Wortebene, 10 aus Vektoren eines kleinen Encoders (33M) |
| `standard` | das mitgelieferte Grundmodell Ben v1 und der Rückfall darauf |
| `online` | je Brain ein begrenzter Zusatz zum eingefrorenen Grundmodell, lernt aus einzelnen Rückmeldungen |
| `ben` | der Betriebsweg von Ben v2.0: 42 Merkmale in einem Aufruf |
| `distill` | weiche Ziele aus Urteilen und Lehrerpunkten, Probe auf Testfragen im Training |
| `multivec` | 1-Bit-Teilvektoren (RaBitQ) mit MaxSim; nicht im Standard |
| `cover` | Lazy Greedy für Relevanz + Fragewort-Abdeckung + Sitzungsstreuung unter Byte-Budget |

Beide Modelle lassen sich mit `to_text`/`from_text` bitgenau speichern; kaputte Dateien werden abgelehnt.
Training und Auswertung sind ohne Zufall von außen: gleiche Eingabe auf gleicher Plattform, gleiches Ergebnis.

## Ben v2.0

```rust
corpus.ben(frage, &fragevektor, &textvektoren, &kandidaten, &mut puffer, &mut x)?;   // 42 Merkmale
let modell = train_blend(&zeilen, &BilinearParams::default());                       // linear und bilinear gemittelt
```

„v1.0“ heißt hier die Fusion unten **mit** Encoder (47 Merkmale, `OnlineParams::default()`), nicht das mitgelieferte
`ben-v1` (37 Merkmale, ohne Encoder). Gegen `ben-v1` ist nicht gemessen, und Gewichte von v2.0 liegen nicht bei.
Vergleich, nDCG@10, drei Läufe, Kaltstart ohne den jeweiligen Datensatz:

| | LoCoMo | BEAM 100K | SciFact | FiQA | CoSQA |
|---|---:|---:|---:|---:|---:|
| v1.0 kalt | 50,1 | 44,4 | 72,3 | 33,0 | 46,4 |
| v2.0 kalt | 50,3 | **48,8** | 72,6 | 33,8 | **48,8** |
| v1.0 nach 200 Updates | 54,5 | 46,3 | 72,5 | 33,3 | 47,5 |
| v2.0 nach 200 Updates | 53,9 | **49,2** | 73,0 | 33,9 | **49,3** |

* Fett: Unterschied gesichert. Auf LoCoMo, SciFact und FiQA ist keiner nachweisbar, **die Lücke zum Cross-Encoder auf
  LoCoMo (62,2) bleibt**.
* **Umsortieren 0,61 / 1,72 ms** (p50 / p99) auf einem Kern, vorher 3,22 / 12,30 ms. Der Encoder der Frage kommt mit
  3,2 / 5,7 ms dazu. Je Text genügt ein Vektor, die Tokenvektoren (bis 16 KB) entfallen.
* **5 bis 10 Rückmeldungen ändern nichts Messbares**, erst ab etwa 25 wird das Lernen sichtbar.
* `multivec` (1-Bit-Teilvektoren) und `OnlineParams::margin` haben nichts gebracht und sind nicht im Standard.

Gewichte aus eigenen Daten und Lehrerpunkten (rund 4 KB; bricht ab, wenn eine Testfrage im Training steht):

```bash
cortex-realbench destillieren --zeilen zeilen.jsonl --lehrer bge=punkte.jsonl --sperre test.jsonl --aus ben.txt
```

Alle Zahlen, Protokoll und was nicht getragen hat: `ben-v2-2026-12.md`.

## Ben Fusion und Online-Anpassung

```rust
let mut brains = Brains::new(Arc::new(grundmodell), OnlineParams::default())?;
brains.score("brain-a", &pool, &mut punkte)?;
brains.update("brain-a", &pool, &Feedback { helped: &[3], shown: &[0, 1, 2, 3] })?;
let stand = brains.export("brain-a");   // gilt nur fuer diesen Mandanten und dieses Grundmodell
```

- **Fusion.** Lévy-Masse, Residual Pursuit und Pfadsignal aus `cortex-ben` werden Merkmale neben den 32
  bisherigen. Kegel und Sliced Wasserstein fehlen, sie waren in der ersten Messung ohne Nutzen. Die Vektoren
  der Einheiten entstehen beim Schreiben, zur Abfragezeit läuft der Encoder nur über die Frage.
- **Anpassung.** Bayessche Paar-Regression mit voller Kovarianz um das Grundmodell, dazu eine feste Tabelle
  für Wortpaare. Belegte Richtungen bewegen sich später kaum noch; so bleiben frühe Korrekturen erhalten.
- **Speicher.** 35 280 Bytes je Brain, unabhängig von der Zahl der Updates. Ist `max_brains` erreicht, gibt es
  einen Fehler statt einer stillen Verdrängung. `forget(brain)` löscht den Zusatz.
- **Isolation.** Das Grundmodell hat keinen Schreibweg, jeder Schreibzugriff nennt genau einen Mandanten.
  Negativtests: `updates_of_tenant_a_never_touch_tenant_b`, `interleaving_other_tenants_changes_nothing`,
  `state_is_bound_to_tenant_and_base`. Die Bindung im Export ist eine Prüfsumme gegen Verwechslung, keine
  Signatur.

### Ergebnis

nDCG@10 in Prozent. Alle Verfahren ordnen denselben Pool (BM25+ Top 50, im Chat plus Nachbarn). Der Kaltstart
hat vom jeweiligen Datensatz nichts gesehen. Updates: Mittel aus drei Strömen, Auswertung auf anderen Fragen.
**Diese Tabelle misst das Lernen ohne jeden Schutz** (`min_updates` 0, `anchor` 0, `Guard::OFF`). Die Zahlen des
wählbaren Einstiegsschutzes stehen im Abschnitt [Einstiegsschutz](#einstiegsschutz-der-online-anpassung).

| Datensatz (Fragen) | BM25+ | bge-small, nur Kosinus (33M) | Cross-Encoder (568M) | Fusion kalt | 10 Updates | 50 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LoCoMo (200) | 38,0 | 44,7 | **62,2** | 50,4 | 50,3 | 53,6 | 56,8 |
| BEAM 100K (141) | 31,2 | 42,8 | 37,2 | 45,8 | 48,0 | 49,0 | **49,0** ¹ |
| SciFact (200) | 65,6 | 69,0 | 69,2 | 72,2 | 72,1 | 72,3 | **72,5** |
| FiQA (200) | 23,4 | 32,7 | 33,2 | 32,4 | 33,3 | 33,0 | 33,2 |
| CoSQA (200) | 33,4 | 49,2 | 42,5 | 46,6 | 47,0 | 48,2 | **49,4** |

¹ BEAM gibt nur rund 160 Updates her, nicht 200.

Recall@1/3/5/10, Intervalle, Ablationen und Protokoll:
`jev2-fusion-2026-12.md`.

- **Gegen den 568M-Cross-Encoder** nach allen Updates: besser auf BEAM (+11,8), CoSQA (+6,9) und SciFact
  (+3,3), gleichauf auf FiQA, **schlechter auf LoCoMo (−5,4)**. Kalt liegt LoCoMo 11,8 Punkte zurück.
- **Das Lernen hilft** gesichert auf LoCoMo (+6,4), BEAM (+3,2) und CoSQA (+2,8). Auf SciFact (+0,3) und FiQA
  (+0,7) ist kein Gewinn nachweisbar.
- **Die nicht-euklidischen Signale bringen wenig:** gesichert nur auf BEAM (kalt +2,1, nach Updates +0,7). Der
  Gewinn der Fusion kommt aus dem kleinen Encoder und der Anpassung.
- **Reiner Kosinus von bge-small ist stark:** auf CoSQA schlägt er die kalte Fusion um 2,6 Punkte und liegt
  nach 200 Updates gleichauf, auf FiQA ist er durchgehend gleichauf.

### Lernkurve bis 1 000 Rückmeldungen

Gemessen mit der heutigen Vorgabe (Wächter an) gegen den Cross-Encoder (568M). Kein Anwendungsfall zeigt einen gesicherten Schnittpunkt durch
Lernen: auf CoSQA liegt Ben mit bge-small schon kalt vorn, auf FiQA gleichauf, auf LoCoMo auch nach 1 000 Updates 9 Punkte zurück. Ben v1 ohne
Encoder überholt ihn nirgends. Zahlen und Grenzen: `lernkurve-2026-12.md`.

### Zeit und Speicher

4 vCPU ohne GPU. Encoder und Cross-Encoder mit 4 Threads, der Rest mit einem. 50 bis 64 Kandidaten je Frage.

| Datensatz | Merkmale p50 / p99 | Punkte p50 / p99 | Update p50 / p99 | 568M-Cross-Encoder, Median / längste von 20 |
|---|---:|---:|---:|---:|
| LoCoMo | 1,4 / 2,9 ms | 0,08 / 0,22 ms | 0,04 / 0,12 ms | 2,5 / 3,6 s |
| BEAM 100K | 9,6 / 22,7 ms | 0,15 / 0,31 ms | 0,05 / 0,21 ms | 8,7 / 12,9 s |
| SciFact | 5,8 / 12,4 ms | 0,12 / 0,32 ms | 0,05 / 0,24 ms | 7,5 / 9,0 s |
| FiQA | 5,9 / 13,4 ms | 0,12 / 0,23 ms | 0,05 / 0,17 ms | 7,9 / 10,5 s |
| CoSQA | 2,0 / 4,5 ms | 0,05 / 0,11 ms | 0,03 / 0,07 ms | 5,0 / 6,3 s |

Dazu kommen je Frage 6,5 / 16,5 ms (p50 / p99) für den Encoder. Er belegt 122 MiB, der Cross-Encoder 1 386 MiB.
Für den Cross-Encoder sind 20 Fragen je Datensatz zu wenig für ein p99. Der Benchmark selbst braucht bis zu
2 040 MiB, weil er alle Datensätze gleichzeitig hält; ein sauberer Spitzenwert der Fusion allein fehlt.

### Grenzen der Anpassung

- **Sie glaubt der Rückmeldung.** Zufällige Rückmeldungen drücken nDCG@10 auf 5 bis 12 Punkte. Der Schaden
  bleibt im betroffenen Brain, dort ist er aber groß. Vor einem Einsatz braucht es eine Prüfung der Quelle. Der
  Einstiegsschutz (unten) mildert das, beseitigt es aber nicht.
- **Anpassen kostet anderswo.** Auf den fremden Datensätzen des Kaltstarts sinkt nDCG@10 um 0,2 bis 1,1
  Punkte, nach LoCoMo um 3,5. Frühe Korrekturen im eigenen Brain bleiben im Test erhalten.
- **Fachjargon ist nur im konstruierten Test belegt** (20 Korrekturen). Auf echten Daten bringt der Wortteil
  höchstens +0,5 Punkte. Wechselnde Wahrheit über die Zeit (`drift`) ist nicht gemessen.
- Rückmeldungen sind simuliert: genau ein geholfener Treffer je Frage. Echte Nutzer sind seltener eindeutig.
- Der Cross-Encoder lief untrainiert und ohne Rückmeldungen; mit derselben Anpassung wäre er wohl besser. In
  zwei Stichproben haben weder int8 noch die Grenze von 256 Tokens ihn benachteiligt.
- Nur englische Daten, gemessen ist das Finden der Belege, nicht die Güte von Antworten.
- **Kein Vergleich mit der Jev-API:** dafür lag kein Zugang vor.

## Mitgeliefertes Grundmodell Ben v1

```rust
let brains = Brains::with_ben(OnlineParams::default())?;   // jedes neue Brain beginnt bei Ben v1
let l = load_or_ben(Some(pfad))?;                          // eigene Gewichte, sonst Ben v1 (l.builtin)
```

333 Gewichte, 3,7 KB, in das Crate eingebaut. Gelernt auf 1 949 Fragen aus den **Trainingsteilen** von SciFact, FiQA,
CoSQA und NFCorpus. Eine fehlende Datei führt zu Ben v1, eine kaputte ist ein Fehler. nDCG@10 in Prozent, gemessen
am 22.12.2026 auf Testfragen, einmal und ohne Nachstellen:

| Datensatz (Fragen) | BM25+ | Ben v1 | Differenz, 95 % |
|---|---:|---:|---|
| SciFact (200) | 65,1 | 68,9 | +3,9 [+1,8; +6,0] |
| FiQA (200) | 23,4 | 25,6 | +2,2 [+0,6; +3,9] |
| CoSQA (200) | 33,4 | 39,1 | +5,8 [+3,4; +8,2] |
| NFCorpus (200) | 30,6 | 30,7 | +0,0 [−1,2; +1,2] |
| LoCoMo (400), nie im Training | 39,5 | 45,1 | +5,6 [+3,5; +8,0] |

Die kalten Modelle aus `ben-fusion --modelle` taugen nicht als Vorgabe: sie lernen auch auf den Auswertungsfragen der
übrigen Datensätze. Quellen mit Prüfsummen, Lizenzhinweis und Grenzen: [`ben-v1.json`](modell/ben-v1.json).
Nachbauen: `realbench/scripts/ben_v1.sh <ordner>`.

## Messung ohne Encoder

Ergebnis, Vergleich mit Cross-Encodern und Grenzen:
Dossier,
Rohtabellen: `ltr-2026-12.md`.

```bash
cd cortex-rs && cargo test --release -p cortex-ltr
B="cargo run --release -p cortex-realbench -- ltr --locomo locomo10.json --lme longmemeval_s_cleaned.json --beam beam_retrieval.json"
$B                      # Kreuzvalidierung nach Gespräch, alle Arme ohne neuronale Modelle, wenige Minuten auf 4 Kernen
$B --pool 200,60        # tiefer Pool
$B --cascade            # Güte und Zeit der Kaskade
$B --dump pool.jsonl    # Paare für realbench/scripts/score_onnx.py, danach $B --scores name=datei
```

Datenquellen und Prüfsummen stehen in `realbench/scripts/public_bench.sh`.

## Kalibrierte Wahrscheinlichkeiten

```rust
let set = CalSet { score: &punkte, relevant: &urteile, groups: &enden, weight: &gewichte };  // ungesehene Fragen!
let eichung = Calibrator::fit(&set, Method::Isotonic, Input::Pool)?;
eichung.calibrate(&punkte_eines_pools, &mut wahrscheinlichkeiten);                           // jede in [0, 1]
```

Gemessen am 22.12.2026, Mittel über sieben Datensätze, Fusion ohne Encoder. Das Modell hat den Datensatz nie
gesehen, geeicht wurde auf der einen Hälfte seiner Gespräche, gemessen auf der anderen
(alle Zahlen):

| Verfahren | Brier | ECE (10 gleich breite Fächer) | ECE (10 gleich volle) |
|---|---:|---:|---:|
| ungeeicht, Sigmoid des Punkts | 0,2298 | 0,3471 | 0,3480 |
| ungeeicht, Softmax im Pool | 0,0307 | 0,0226 | 0,0217 |
| immer die Grundrate | 0,0333 | 0,0018 | 0,0076 |
| Platt, Punkt | 0,0275 | 0,0061 | 0,0054 |
| Platt, Pool | 0,0280 | 0,0054 | 0,0062 |
| isotonisch, Punkt | **0,0274** | 0,0054 | 0,0055 |
| isotonisch, Pool | 0,0277 | **0,0042** | **0,0050** |
| isotonisch, Pool, geeicht auf **fremden** Datensätzen | 0,0310 | 0,0306 | 0,0302 |

* Der Sigmoid ist kein ernster Gegner: der listenweise Verlust legt den Nullpunkt der Punkte nicht fest. Der faire
  Vergleich ist der Softmax: ECE etwa ein Fünftel, Brier rund 10 % besser.
* **Mit fremden Daten geeicht bringt es nichts** gegenüber dem Softmax. Jeder Bestand braucht eigene Urteile.
* Nur rund 1 bis 14 % der Kandidaten sind Belege. Wer immer die Grundrate sagt, hat deshalb einen kleinen Brier und
  ECE, trennt aber nichts. Auf CosQA ist der Gewinn gegen die Grundrate fast null.
* Zeit je Pool: p99 höchstens 0,0011 ms (im Mittel 36 Kandidaten, ein Thread).
* Kein Vergleich mit einem anderen Kalibrator oder dessen Modell; gemessen ist nur gegen die Zeilen oben.

## Einstiegsschutz der Online-Anpassung

Wählbar, **im Standard aus** (`min_updates` 0, `anchor` 0). Der Standardschutz ist der Wächter (`Guard`, PR #1908, siehe
`src/online.rs`). Beide lassen sich zusammen einschalten; die Zahlen unten gelten für den Einstiegsschutz
allein (`Guard::OFF`), sie sind nicht mit denen des Wächters vergleichbar.

Bis `min_updates` (hier 25) Rückmeldungen antwortet ein Brain **bitgleich** mit dem Grundmodell, lernt aber mit.
Danach wirkt `n / (n + anchor)` des Gelernten (hier `anchor` 25), das ist ein L2-Anker auf das Grundmodell.
nDCG@10 in Punkten gegenüber dem kalten Modell, Mittel über sieben Datensätze und sechs Ströme, ohne Encoder:

| Rückmeldungen | 10 | 25 | 50 | 200 |
|---|---:|---:|---:|---:|
| ohne Einstiegsschutz | +1,24 | +2,43 | +3,25 | +4,91 |
| **Einstiegsschutz** (25, Anker 25) | **0,00** | +1,36 | +2,26 | +4,59 |
| schlechtester Datensatz (FiQA), ohne Einstiegsschutz | −0,53 | −0,69 | −0,61 | −0,06 |
| schlechtester Datensatz (FiQA), Einstiegsschutz | **0,00** | −0,51 | −0,42 | −0,12 |
| zufällige Rückmeldungen, ohne Einstiegsschutz | −20,52 | −26,29 | −29,87 | −31,38 |
| zufällige Rückmeldungen, Einstiegsschutz | **0,00** | −1,71 | −4,54 | −12,41 |

* Unter 25 Rückmeldungen kann nichts schlechter werden. **Der Schutz kostet dafür Gewinn**: wo frühes Lernen hilft
  (LoCoMo, BEAM, CosQA), kommt er später an.
* Ab 25 kann es weiter leicht schlechter werden (FiQA), nur weniger. Der Anker ist vor allem Versicherung gegen
  schlechte Rückmeldungen.
* „200“ heißt bei kurzen Strömen: so viele, wie es gab (LongMemEval-S rund 94).

```bash
B="cargo run --release -p cortex-realbench -- ben-fusion --locomo F --lme F --beam F --beir F"
$B --eichen     # rund 20 s auf 4 Kernen
$B --schutz     # rund 30 s
```

## Kaskade nach Abstand

Stufe 1 rechnet die Merkmale, die nur den Kandidaten selbst brauchen, und ordnet bilinear. Liegt der Erste mindestens
`threshold` vor dem Zweiten, ist das die Antwort. Sonst bekommt Stufe 2 alle 32 Merkmale.

```rust
let schwelle = calibrate(&abstand_und_verlust, 0.005);     // oder threshold_for(&abstaende, 0.25)
let kaskade = Cascade { quick, threshold: schwelle };
let stufe = kaskade.score(&corpus, frage, &kandidaten, (&mut scratch, &mut x), &mut punkte, |x, punkte| {
    gbdt.score(x, punkte);                                 // hier passen auch Punkte aus Rückmeldungen hinein
});
```

Bezug ist Stufe 2 für jede Frage (bilinear + GBDT). Schwelle für 25 % tief, verschachtelt kalibriert: kein Modell und
keine Schwelle hat die Testfrage gesehen. Zeit ohne Abruf auf einem Kern.

| | LoCoMo | LongMemEval-S | BEAM 100K |
|---|---:|---:|---:|
| in Stufe 2 | 24 % | 22 % | 37 % |
| p50: Stufe 2 immer → Kaskade, ms | 0,67 → **0,06** | 1,00 → **0,11** | 1,29 → **0,25** |
| p99, ms | 1,06 → 0,90 | 1,52 → 1,15 | 1,99 → 1,99 |
| Mittel, ms | 0,67 → 0,21 | 1,02 → 0,27 | 1,33 → 0,65 |
| nur Stufe 1, p50 / p99, ms | 0,05 / 0,11 | 0,10 / 0,24 | 0,20 / 0,39 |
| Hit@1 | 46,3 → 45,1 | 73,4 → 72,8 | 48,7 → 47,0 |
| R@3 | 59,0 → 57,2 | 76,0 → 74,3 | 45,0 → 44,2 |
| R@10 | 70,8 → 69,3 | 88,8 → 89,0 | 56,8 → 56,7 |
| zum Vergleich: bilinear mit allen Merkmalen, ohne Kaskade | | | |
| p50 / p99, ms | 0,18 / 0,36 | 0,41 / 0,89 | 0,74 / 1,39 |
| Hit@1 / R@3 / R@10 | 47,5 / 59,0 / 70,4 | 71,9 / 75,4 / 88,8 | 46,8 / 44,6 / 56,1 |

Das Ziel von 0,3 ms für Stufe 1 hält der Median überall, p99 auf BEAM nicht (0,39 ms).

* **Der Median sinkt stark, p99 kaum.** Etwa jede vierte Frage geht den langen Weg, und der ist nicht kürzer geworden.
* **Es kostet Güte**, bis zu 1,7 Punkte bei Hit@1 und R@3. Mit `calibrate` auf höchstens 0,5 Punkte Verlust gehen 56 bis 75 % der Fragen in
  Stufe 2; ganz ohne Verlust 95 % und mehr. 10 bis 25 % tief ohne Verlust gibt es auf diesen Daten nicht.
* **Das bilineare Modell allein ist oft die bessere Wahl.** Mit allen Merkmalen, ohne Kaskade und ohne GBDT liegt es bei
  R@3 und R@10 im Rauschen gleichauf mit Stufe 2, und sein p99 ist niedriger als das der Kaskade. Die Kaskade lohnt
  sich erst, wenn Stufe 2 deutlich teurer ist als GBDT, etwa ein Cross-Encoder. Das ist nicht gemessen.
* **Der Abstand in BM25+ taugt nicht als Stufe 1:** 11 bis 16 Punkte weniger Hit@1 bei 25 % tief.
* **Rückmeldungen wirken nur in Stufe 2.** `online` lässt sich dort einsetzen
  (`feedback_works_as_the_deep_stage_and_only_there`), aber wo Stufe 1 aufhört, bleibt eine Korrektur des Nutzers ohne
  Wirkung. Für ein Brain mit Rückmeldungen (`Brains::updates` > 0) deshalb `threshold` auf unendlich setzen. Güte und Zeit
  mit Rückmeldungen sind für die Kaskade nicht gemessen; diese Datensätze enthalten keine.
* Der Anteil in Stufe 2 schwankt: dieselbe Schwelle schickt 22 % (LongMemEval-S) bis 37 % (BEAM) weiter.

Rohtabellen: `ltr-cascade-2026-12.md`.

## Versuch: 2-Bit-MaxSim und Klick-Gedächtnis

Mit `--features experimental-ben-physics` (im Standard aus) kommt das Modul `physics` dazu. Das Klick-Gedächtnis bringt bei
wiederkehrenden Fragen im Mittel +7,6 Punkte nDCG@10 (simulierte Klicks), Jev holt es im Kaltstart nicht ein. Messung und
Grenzen: `REPORT.md`.

## Grenzen

- Ein Beleg ohne gemeinsames Wort mit der Frage ist für die Merkmale nur über Nachbarn und Position sichtbar.
- Auf fremden Daten bleibt nur ein Teil des Gewinns. Ohne eigene Trainingsdaten nicht einschalten.
- Fragen über 64 verschiedene Wörter werden abgeschnitten.
- `cover`: die Garantie `(1 − 1/e)/2` gilt nur für `gamma = 1`.
- Zerlegtes Hangul (Jamo) und Texte ohne Leerzeichen außer Chinesisch, Japanisch und Koreanisch, etwa Thai, werden nicht
  in Wörter getrennt.

## Härtung

`tests/hardening.rs` und `tests/leaks.rs` prüfen mit festem Zufallskeim. Zugesagt ist:

- **Endliche Punkte** für jeden Text und jeden Abrufpunkt. NaN und Negatives zählen als 0.
- **Gleich aussehende Wörter sind gleich** (`src/marks.rs`): zusammengesetzte und zerlegte Umlaute, arabische und
  hebräische Vokalzeichen, Richtungszeichen, weiche Trennzeichen, türkisches `İ`, griechisches Schluss-Sigma. Für alle
  anderen Texte sind Wortnummern und Punkte unverändert, Ben v1 gilt also weiter. Ein gespeicherter Online-Zustand bleibt
  lesbar; nur was er zu Wörtern mit solchen Zeichen gelernt hat, greift nicht mehr.
- **Mandanten:** ein Brain braucht einen Namen von 1 bis 256 Byte. Der leere Name wird beim Lernen und Laden abgelehnt.
- **Geladene Zustände** halten dieselben Grenzen ein wie gelernte. Wer `max_shift` senkt, muss Zustände darüber neu lernen.
- **Obergrenzen der Einstellungen:** `tau` bis 1 000; `weight`, `word_rate` und `max_shift` bis 1 000 000.
- **Gleiche Ausgabe** je Lauf und unter 16 Threads, kein wachsender Speicher im Dauerbetrieb.
