# Suchen und Ordnen im Speicher: Ben v1 in openCacheDB

Stand 23.12.2026. **Versuch**, hinter dem Cargo-Schalter `experimental-storage-native-rerank`, im Standard aus.

## Ergebnis

Abruf und Reranking (beste 20 aus 100 000 Texten, ein Thread, Intel Xeon 2,1 GHz):

| | p50 | p95 | p99 | Zuteilungen je Frage |
|---|---:|---:|---:|---:|
| **im Speicher**, allein gemessen | **0,85 ms** | 2,03 ms | 2,73 ms | **0** |
| **im Speicher**, abwechselnd mit den anderen | 0,98 / 1,06 / 1,05 ms | 2,32 / 2,56 / 2,47 ms | 2,97 / 3,43 / 3,26 ms | **0** |
| entkoppelt, Bibliotheken im selben Prozess, allein | 2,34 ms | 6,50 ms | 8,56 ms | 375 |
| entkoppelt, Ben als Dienst (JSON über Unix-Socket), allein | 4,41 ms | 9,93 ms | 12,63 ms | 1 504 |

**Ziel „p50 unter 1,0 ms, keine Zuteilung“:**

* Keine Zuteilung: **erreicht**, durch einen Test gesichert.
* p50: **erreicht, wenn die Suche allein läuft. Knapp verfehlt** (zwei von drei Läufen, 5 bis 6 %), wenn fremde Arbeit
  dazwischen die Caches leert. Auf einem ausgelasteten Server gilt eher die zweite Zahl.
* Das Ziel galt nur für p50. p95 liegt in jedem Fall über 2 ms.

**Der Ordner heißt „100x“, gemessen ist das nicht.** Es sind 2,5- bis 2,8-mal so schnell wie die vorhandenen Bibliotheken
und 4- bis 5-mal so schnell wie ein Dienst mit JSON (p50).

**Die Güte ist dieselbe.** nDCG@10 über 1 271 Testfragen: 0,3290 im Speicher, 0,3290 mit den Bibliotheken. 99,98 % der
besten 20 stimmen überein. Der Dienst liegt bei 0,3229: er kennt nur die 50 Texte, die er bekommt, und damit andere
Worthäufigkeiten.

## Was verglichen wird

* **`fusion`**: `HotStore::search`.
* **`library`**: der stärkste entkoppelte Gegner aus dem, was es im Repo gibt. BM25+ mit Block-Max WAND
  (`cortex-index`), `cortex_ltr::Corpus` und Ben v1, dann `HotStore::get_many`. Kein JSON, kein Socket.
* **`ipc`**: derselbe Abruf, dann gehen die Texte der 50 Kandidaten als JSON an Ben. **Diesen Dienst gibt es so nicht**,
  er ist für den Vergleich gebaut. Die API rechnet Ben heute in Go im eigenen Prozess (`api/internal/ben`); das ist
  hier nicht gemessen.

Der Vergleich ist an einer Stelle ungleich: `library` braucht einen fertigen, unveränderlichen BM25-Index. Der Slab nimmt
Texte einzeln auf und gibt sie einzeln wieder her.

openCacheDB hatte bisher **keine Texte und keine Suche**, nur Ereignisse (`UsageEvent`) unter einem Schlüssel. Der
Versuch bringt beides mit.

## Weitere Größen

p50 / p95 / p99 in ms, 648 Fragen aus FiQA:

| Texte | im Speicher, allein | im Speicher, abwechselnd | Bibliotheken, abwechselnd | gleiche beste 20 |
|---:|---:|---:|---:|---:|
| 10 000 | 0,45 / 0,78 / 0,99 | 0,60 / 1,09 / 1,48 | 2,04 / 3,77 / 4,32 | 100 % |
| 57 638 (FiQA ganz) | 0,86 / 1,74 / 2,20 | 1,07 / 2,35 / 2,92 | 3,26 / 6,94 / 8,99 | 100 % |

## Arbeitsspeicher

| Je 100 000 Texte (im Mittel 124 Wörter) | MiB |
|---|---:|
| Slab: Wortlisten, Signaturen, Schlüssel, Wortschatz | 137,4 |
| Bibliotheken: `Corpus`, BM25-Index, Schlüssel | 161,1 |
| zum Vergleich: der Punkt-Index der Ereignisse allein | 6,0 |

15 % weniger als entkoppelt, aber **23-mal so viel wie die Ereignisse selbst**. Die Texte im Klartext stehen in keiner der
Zahlen; `ipc` braucht sie zusätzlich, der Slab nicht.

**Kleine Mandanten sind teuer:** ein Text belegt 137 KiB, 100 Texte 3,2 MiB, 1 000 Texte 5,8 MiB. Jede der zwölf
Längenklassen legt einen ganzen Block für 512 Texte an. Bei vielen kleinen Mandanten wäre das untragbar.

## Aufbau

1. **Signatur.** Jedes Wort setzt sechs Bit, weitere ab zwei und ab vier Vorkommen. Abgelegt ist sie spaltenweise: eine
   ausgerichtete Cache-Zeile hält ein Bit für 512 Texte.
2. **Obere Schranke.** Ein Block hält nur Texte ähnlicher Länge. Damit ist je Spalte bekannt, wie viel BM25+ sie höchstens
   beiträgt. Ein bitweiser Addierer summiert das für 512 Texte zugleich.
3. **Genau nachrechnen**, nach fallender Schranke, bis keine übrige Zeile mehr unter die besten 50 kommen kann. Dann ist
   die Auswahl **bewiesen** dieselbe wie bei vollständigem BM25+. Bei 4 096 Zeilen ist Schluss; `Outcome::exact` sagt, ob
   der Beweis gelang (99,76 % der Fragen; bei den übrigen fehlte er, falsch sein muss das Ergebnis nicht).
4. **Ben v1** liest die Wortnummern direkt im Slab: alle 37 Merkmale und das unveränderte Modell.

**Abweichung vom Auftrag:** verlangt waren 1-Bit-Signaturen je Text *und je Wort*. Je Text gibt es sie. Je Wort hält der
Slab ganze Wortnummern (32 Bit): Ben braucht Worthäufigkeit, Reihenfolge und Mengenvergleich, die ein Bit nicht hergibt.
Dafür ist es wirklich Ben v1 und keine Näherung.

## Die Durchgänge

100 000 Texte, abwechselnd gemessen, je ein Lauf. Zeiten je Stufe sind Mittelwerte in ms. Stand 1 bis 5 sind
Zwischenstände, deren Code nicht im Repo liegt; ihre Ausgaben stehen in `roh/stand-*.txt`.

| Stand | p50 | Signatur | BM25 | Ben | bewiesen | gleiche beste 20 |
|---|---:|---:|---:|---:|---:|---:|
| 1 Prototyp: Signatur je Text in einer Zeile | 9,32 | 6,87 | 1,20 | 1,27 | – | 72,5 % |
| 2 spaltenweise, obere Schranke | 3,53 | 0,54 | 1,63 | 1,28 | 5,0 % | 74,9 % |
| 3 sechs Bit je Wort, Breite nach Textlänge | 2,59 | 1,06 | 0,44 | 1,17 | 97,2 % | 99,90 % |
| 4 Ben: eine Tabelle statt paarweiser Vergleiche | 1,56 | 1,00 | 0,37 | 0,28 | 97,9 % | 99,91 % |
| 5 gleiche Spalten nebeneinander | 1,03 | 0,62 | 0,22 | 0,27 | 97,9 % | 99,91 % |
| Endstand (drei Läufe) | 0,98 bis 1,06 | 0,38 bis 0,42 | 0,47 bis 0,52 | 0,27 bis 0,29 | 99,76 % | 99,98 % |

* **Stand 1 war 3,7-mal so langsam wie die Bibliotheken und schlechter** (nDCG@10 0,3040 statt 0,3290).
* **Stand 2** war schnell, aber die Schranke zu weit. Seltene Wörter trafen durch Bitkollisionen Tausende falsche Texte.
  Mehr Zeilen nachzurechnen half der Güte (4 096 Zeilen: 96,7 %), kostete aber 6,8 ms. Geholfen hat eine bessere Signatur.
* **Vor Stand 5** war die Vermutung falsch, die Zeit gehe ins Rechnen. Gezählt wurden 16 175 gelesene Cache-Zeilen je Frage
  zu rund 57 ns, also Warten auf den Speicher. Ein Bau mit AVX2 brachte nur rund 10 %. Deshalb gibt es hier kein `unsafe`.
* **Der Endstand** ist gegenüber Stand 5 vor allem genauer, nicht schneller: ein zweiter Anlauf mit bis zu 4 096 Zeilen hebt
  den Anteil der Beweise und verlängert dafür p95 (2,0 auf 2,3 bis 2,6 ms). Das Auslesen der Liste zählt seither zu BM25.

## Geprüft

* Ben im Slab gegen `cortex_ltr::Corpus`: **bitgleich**, 600 zufällige Kandidatenlisten je Lauf.
* Suche gegen erschöpfendes BM25+, `Corpus` und Ben: Schlüssel, Reihenfolge und Punkte bitgleich, bei kleinen Beständen
  und bei 12 000 Texten.
* Die Schranke liegt nie unter den genauen Punkten, auch nach dem Löschen.
* Beliebige Folgen aus Schreiben, Ersetzen und Löschen; ein Text, der zu spät kommt; gleichzeitige Schreiber und Leser;
  Mandantentrennung bis in die Worthäufigkeiten; das Speicherbudget; keine Zuteilung bei warmem Puffer.
* Vier eingebaute Fehler fallen auf: zu kleine Schranke, vergessenes Löschen, verspäteter Text, zu frühes Aufhören. Der
  verspätete Text blieb zuerst unentdeckt; dafür kam ein eigener Test dazu.

## Grenzen

* **Texte sind nicht dauerhaft.** WAL und Parquet kennen sie nicht. Nach jedem Öffnen müssen sie mit `attach_text` wieder
  hinein, rund 20 µs je Text.
* **Schreiber warten auf Suchen** desselben Mandanten und umgekehrt. Wie sich das unter gemischter Last verhält, ist nicht
  gemessen. Verdoppelt sich ein Streifen, kopiert ein Schreiber unter der Sperre bis zu 8 MiB.
* **Nur ein Thread, eine Maschine** (geteilte VM). Zwischen gleichen Läufen schwankt p50 um rund 10 %, zwischen Ständen des
  Tages lagen für denselben Fall allein auch 0,70 ms. Auf ARM ist nichts gemessen.
* 87 058 der 100 000 Texte sind echt (FiQA, CoSQA, SciFact, NFCorpus). Die übrigen 12 942 sind je zwei Hälften echter Texte.
* Nach dem Löschen werden Wortnummern neu vergeben, und Summen laufen in anderer Reihenfolge. Kippt dabei ein Gleichstand,
  ändert sich ein Punkt von Ben sichtbar (ein Fall in rund 670 000: 7,466 statt 7,422).
* Ein Suchbegriff, der im Text nicht wörtlich vorkommt, findet nichts: der Abruf ist lexikalisch.
* Der Schalter ist in keinem CI-Lauf an. Die Tests hier laufen nur von Hand.

## Empfehlung

Nicht einschalten. Das Verfahren trägt: gleiche Ergebnisse, 2,5-mal so schnell, keine Zuteilung. Vor einem Einsatz fehlen
dauerhafte Texte, kleinere erste Blöcke für kleine Mandanten und eine Messung mit gleichzeitigen Schreibern.

## Nachmessen

```bash
bench/experimental-fusion-100x/daten.sh ~/fusion      # Prüfsummen aus realbench/scripts/ben_v1.sh
cd cortex-rs
F="--features experimental-storage-native-rerank"
cargo test --release -p opencachedb-hot $F
cargo test --release -p cortex-ltr $F
cargo run --release -p opencachedb-hot $F --example fusion_bench -- ~/fusion/corpus.txt 100000 1 ~/fusion/queries_*.tsv
ONLY=fusion cargo run --release -p opencachedb-hot $F --example fusion_bench -- ~/fusion/corpus.txt 100000 2 ~/fusion/queries_*.tsv
```
