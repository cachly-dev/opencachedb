# cortex-ben — Reranking-Merkmale für die CPU (Forschungsprototyp)

> Hieß bis 23.12.2026 `cortex-jev2` („Jev 2.0“). Berichte und Dateinamen von davor tragen noch den alten Namen.

Prüft an konstruierten **und** echten Daten, welche nicht-euklidischen Bausteine neben einem
Bi-Encoder etwas bringen. Kein `unsafe`, keine Abhängigkeiten. Nicht an die Engine angeschlossen.

## Ergebnis in Kürze

Auf 500 frischen HotpotQA-Fragen findet die ganze Kette 86,9 % der Belege in den Top 2, der
Cross-Encoder bge-reranker-v2-m3 (568M) 87,8 %. Der Unterschied ist statistisch nicht gesichert
(−0,9 Punkte, 95 %: −3,0 bis +1,1). **Geschlagen ist er damit nicht**: Die Kette liegt gleichauf oder bis zu
3 Punkte dahinter, rechnet aber in Millisekunden statt fast einer Minute je 100 Absätze (ein Thread,
Dokumente vorab kodiert). MiniLM-L6 (22M) liegt 15,7 Punkte zurück. Bekommt der große
Cross-Encoder dieselbe Belegauswahl, steigt auch er, auf 88,8 %.

| Baustein | Urteil | Grund |
|---|---|---|
| Belegauswahl als Menge (4b) | **behalten** | größter Gewinn, hebt jeden geprüften Einzelpunktwert |
| Typisierte Pfade (2) | **behalten, wenn es Kanten gibt** | zweiter großer Gewinn; HotpotQA ist aus Wikipedia-Verweisen gebaut und begünstigt ihn |
| Lévy-Kern (4a) | **nur für Rollenfragen** | Gewicht 0 auf HotpotQA, klarer Gewinn auf PAWS |
| Lorentz-Kegel (1) | **zurückstellen** | ohne trainierte Radien kein gesicherter Gewinn |
| Lokale Sliced Wasserstein (3) | **verwerfen** | Gewicht 0 auf HotpotQA, dabei rund zehnmal so teuer wie MaxSim |
| Bradley-Terry (Mischung) | **behalten** | setzt nutzlose Merkmale von selbst auf 0 |

## Modul 4: Mengen statt Punkte, Reihenfolge ohne Parser

**4a, Lévy-Kern.** Liest man einen Text als Pfad durch den Tokenraum, ist die Lévy-Fläche der
antisymmetrische Teil der zweiten Stufe seiner Pfad-Signatur, der erste Term, der die Reihenfolge
sieht. Das Skalarprodukt zweier Flächen steht schon in der Ähnlichkeitsmatrix `S` von MaxSim:

```text
⟨A(q), A(d)⟩ = ½ Σ_{i<j, k<l} (S_ik·S_jl − S_il·S_jk)      O(m·n) statt O(m²n²)
```

Für zwei Token je Seite ist das `⟨a∧b, c∧d⟩`: Rollen vertauschen dreht exakt das Vorzeichen.

**4b, Belegauswahl.** `F(S) = Σ a_i + Σ_j w_j (1 − Π_g (1 − max_{i∈S∩g} p_ij))`, Facetten sind die
Fragetoken. Kopien derselben Herkunft `g` bringen exakt 0. `F` ist monoton submodular (Beweis in
`pursuit.rs`), gieriges Wählen erreicht also mindestens `1 − 1/e` des Optimums; `bound` liefert
zusätzlich eine Schranke für die konkrete Eingabe.

**Was daran neu ist:** Signaturkerne, äußere Algebra und submodulare Auswahl sind bekannt. Die
Anwendung auf die MaxSim-Matrix und die Regel „max je Herkunft, Noisy-Or dazwischen“ sind hier
hergeleitet. Zwei Suchen fanden dazu keine Vorarbeit; eine Neuheitsprüfung ist das nicht.

## Kritik an der Ausgangsherleitung

* **Die Kegelformel stimmt**, auch gegen f64 nachgerechnet. In f32 versagt die Lehrbuchform aber
  bei fast gleicher Richtung (Eltern-Kind-Paare). `cone.rs` rechnet eine umgestellte Form.
* **Bei gleichen Radien ist der Kegel der Kosinus**, bis auf eine monotone Umrechnung.
  Zufällige Radien sind schlechter als keine. Der Nutzen steckt im Training, nicht in der Geometrie.
* **max-plus mit Zeitschnitt ist kein Halbring.** Ein bester Wert je Knoten verliert gültige Ketten
  (`naives_max_plus_ist_mit_zeitschnitt_falsch`). Exakt wird es mit Pareto-Etiketten.
* **Sliced Wasserstein ist im Fenster blind für Reihenfolge** und verliert bei Teildeckung gegen MaxSim.
* **Reines Bradley-Terry kennt keine absolute Wahrscheinlichkeit**, also auch keine Enthaltung.
  Dafür gibt es Anker (`Comparisons::anchor`).

## Messung 1: HotpotQA (distractor, validation)

Je Frage 10 Absätze, 2 davon Belege. Gewichte, Schwellen, PCA und IDF kommen aus den Fragen 1–300.
Die Fragen 301–700 lagen beim Entwickeln offen (dort 88,6 %, mit anderem Einstellraster 86,6 %) und
zählen nicht. Die Tabelle zeigt die Fragen 701–1200, nach dem Einfrieren des Codes **einmal** gerechnet.
Bi-Encoder: bge-small-en-v1.5, Token auf 64 Dimensionen projiziert.

| Verfahren | Belege in Top 2 | beide in Top 2 | MRR |
|---|---:|---:|---:|
| Kontrolle: Zufall | 21,6 % | 2,4 % | 0,454 |
| nur Kosinus (CLS) | 74,7 % | 53,6 % | 0,945 |
| nur MaxSim Kontext | 69,0 % | 43,2 % | 0,912 |
| nur MaxSim Woerter x IDF | 53,3 % | 19,2 % | 0,845 |
| nur Wasserstein lokal | 59,9 % | 32,8 % | 0,829 |
| nur Kegel | 67,4 % | 42,8 % | 0,881 |
| nur Lévy Kontext | 11,1 % | 1,8 % | 0,312 |
| nur Lévy Woerter | 34,5 % | 8,0 % | 0,628 |
| nur Pfad (Titelverweise) | 51,0 % | 31,8 % | 0,682 |
| MaxSim Kontext, volle 384 Dim. | 73,9 % | 50,4 % | 0,952 |
| Mischung alle | 77,9 % | 60,0 % | 0,940 |
| Mischung nur Standard (Kosinus + MaxSim) | 74,7 % | 53,4 % | 0,946 |
| Mischung alle ohne Pfad | 74,7 % | 53,4 % | 0,944 |
| Mischung ohne Wasserstein | 77,9 % | 60,0 % | 0,940 |
| Mischung ohne Kegel | 78,1 % | 60,6 % | 0,938 |
| Mischung ohne Lévy | 77,9 % | 60,0 % | 0,940 |
| Gegenprobe: Mischung + Deckung einer fremden Frage | 77,9 % | 60,0 % | 0,940 |
| Gegenprobe: Mischung + Deckung als Summe statt Menge | 77,9 % | 60,0 % | 0,940 |
| Mischung alle + Belegauswahl | 86,9 % | 75,4 % | 0,951 |
| Kosinus + Belegauswahl | 82,7 % | 67,4 % | 0,954 |
| MiniLM-L6 + Belegauswahl | 78,5 % | 58,6 % | 0,946 |
| bge-reranker-v2-m3 + Belegauswahl | 88,8 % | 78,4 % | 0,977 |
| Kontrolle: Reihenfolge der Eingabe | 20,2 % | 2,8 % | 0,425 |
| Cross-Encoder MiniLM-L6 (22M, int8) | 71,2 % | 45,4 % | 0,946 |
| Cross-Encoder bge-reranker-v2-m3 (568M, int8) | 87,8 % | 76,6 % | 0,981 |

Gepaarte Differenzen, Belege in Top 2, in Punkten (95 %, Bootstrap):

- Mischung alle − Mischung nur Standard (Kosinus + MaxSim): +3.2 [+1.1, +5.4]
- Mischung alle − Mischung alle ohne Pfad: +3.2 [+1.1, +5.3]
- Mischung alle − Mischung ohne Wasserstein: +0.0 [+0.0, +0.0]
- Mischung alle − Mischung ohne Kegel: -0.2 [-0.9, +0.5]
- Mischung alle − Mischung ohne Lévy: +0.0 [+0.0, +0.0]
- Mischung alle + Belegauswahl − Mischung alle: +9.0 [+7.0, +10.9]
- Mischung alle + Belegauswahl − Gegenprobe: Mischung + Deckung einer fremden Frage: +9.0 [+7.0, +10.9]
- Mischung alle + Belegauswahl − Gegenprobe: Mischung + Deckung als Summe statt Menge: +9.0 [+7.0, +10.9]
- Mischung alle + Belegauswahl − Cross-Encoder MiniLM-L6 (22M, int8): +15.7 [+13.4, +18.1]
- Mischung alle + Belegauswahl − Cross-Encoder bge-reranker-v2-m3 (568M, int8): -0.9 [-3.0, +1.1]
- Mischung alle + Belegauswahl − bge-reranker-v2-m3 + Belegauswahl: -1.9 [-3.9, +0.1]
- bge-reranker-v2-m3 + Belegauswahl − Cross-Encoder bge-reranker-v2-m3 (568M, int8): +1.0 [+0.1, +1.9]

Beide Gegenproben stellen sich auf dem Einstellteil auf `lambda = 0`, also ganz ohne Deckung: Mit der
Deckung einer fremden Frage oder als bloße Summe bringt sie nichts. Der Gewinn kommt aus der Menge.

## Messung 2: PAWS (Satzpaare, oft mit vertauschten Rollen)

1000 Paare zum Einstellen, 2000 zum Prüfen. Dieser Prüfteil wurde beim Entwickeln mehrfach gesehen.

| Verfahren | AUC |
|---|---:|
| nur Kosinus (CLS) | 0,620 |
| nur MaxSim Kontext | 0,622 |
| nur MaxSim Woerter x IDF | 0,516 |
| nur Wasserstein lokal | 0,624 |
| nur Kegel | 0,616 |
| nur Lévy Kontext | 0,641 |
| nur Lévy Woerter | 0,656 |
| Mischung alle | 0,689 |
| Mischung ohne Lévy | 0,616 |
| Cross-Encoder MiniLM-L6 (nicht dafuer trainiert) | 0,533 |
| Cross-Encoder bge-reranker-v2-m3 (nicht dafuer trainiert) | 0,892 |

Gewinn der Mischung durch den Lévy-Kern: +0,073 AUC (95 %: +0,053 bis +0,093).

Der Lévy-Kern hebt die Mischung deutlich, der große Cross-Encoder bleibt aber weit voraus. Im
Ranking hilft der Kern nicht. Das passt zu <https://arxiv.org/abs/2207.02522>: Wortreihenfolge
spielt dort eine kleine Rolle.

## Zeit und Speicher

100 Kandidaten, 12 Fragetoken, 128 Dokumenttoken, ein Thread, Xeon 2,1 GHz (geteilte VM). Spanne der
p50 aus sechs Läufen, je drei mit SSE2 und AVX2. AVX2 brachte keinen messbaren Vorteil. NEON ist
nicht gemessen.

| Baustein | p50 | Bytes je Dokument |
|---|---:|---:|
| Kegel, d=32 / d=64 | 1–3 µs / 1–4 µs | 136 / 264 |
| Pfade, 2000 Kanten, 3 Schritte | 7–14 µs | 656 |
| Sliced Wasserstein, 32 Richtungen | 13,7–22,2 ms | 16 384 |
| MaxSim, d=64 (Vergleich) | 1,1–1,8 ms | 32 768 |
| Lévy-Kern samt MaxSim | 1,3–2,1 ms | 32 768 |
| Belegauswahl, Top 10 | 0,4–0,7 ms | 56 |
| **Ganze Kette bis Top 10** | **1,4–2,5 ms** | **35 224** |

| Vergleich, 100 Absätze (Ø 117 Token) | 1 Thread | 4 Threads |
|---|---:|---:|
| Frage kodieren (bge-small, fp32) | 20 ms | 9 ms |
| MiniLM-L6, 22M, int8 | 5,7 s | 1,9 s |
| bge-reranker-v2-m3, 568M, int8 | 58,7 s | 18,5 s |

Mit Kodieren der Frage sind das rund 22 ms gegen 58,7 s auf einem Thread, also etwa Faktor 2600.
Der Vergleich hat eine Bedingung: Die Dokumente müssen **vorher** kodiert sein (einmal bge-small je
Dokument, 35 KB Ablage). Ein Cross-Encoder kann nichts vorrechnen. Auf einer GPU ist er viel schneller.

## Was nicht belegt ist

* Ein Datensatz, Englisch, 10 Kandidaten je Frage. Nichts ist an cachly-Lektionen gemessen.
* HotpotQA braucht immer genau zwei Belege. Das liegt der Belegauswahl. Bei Fragen mit einem
  Treffer ist kein Gewinn zu erwarten (`auswahl_verworfen_wenn_ein_treffer_genuegt`).
* Beim **ersten** Treffer führt der große Cross-Encoder klar (MRR 0,981 gegen 0,951).
* Die Mischung wurde an 300 HotpotQA-Fragen eingestellt, der Cross-Encoder lief ohne Anpassung und
  als int8. Nachtrainiert oder in voller Genauigkeit kann er besser sein.
* Rollen, Zeitintervalle und Relationen aus freiem Text zu gewinnen ist nicht gebaut. Der
  Zeitschnitt ist nur an konstruierten Graphen geprüft.
* Token liegen als f32 vor; int8 wie in `cortex-cascade` ist nicht umgesetzt.

## Nachrechnen

```bash
cargo test -p cortex-ben                                    # Sätze und Widerlegungstests
cargo run --release -p cortex-ben --example bench           # Zeit und Speicher
python3 crates/cortex-ben/pruefe/export.py <ordner>         # lädt nichts, Dateien siehe Kopf
cargo run --release -p cortex-ben --example realdata -- <ordner>
```
