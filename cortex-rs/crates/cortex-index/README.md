# cortex-index (cortex-rs, Rechenkern)

Reiner Rechenkern fuer die Abfrage der persistenten cortex-rs-Speicherschicht.
Keine Abhaengigkeiten, keine Persistenz: alles rechnet auf Slices
(`&[u32]`, `&[u64]`, `&[i8]`, `&[f32]`), damit cortex-store die Bausteine ueber
eigene Puffer oder ein mmap anbinden kann. Layouts stehen in der Modul-Doku.

| Modul | Baustein |
|---|---|
| `bm25` | BM25+ ueber 128er-Posting-Bloecke (Delta + Bitpacking oder Bitmap), Block-Max WAND, dichter Fensterpfad (Block-Max je 64er-Teilfenster + MaxScore). Top-k bitgleich zum erschoepfenden Lauf. |
| `vector` | Zwei Stufen: 1-Bit-Codes, XOR + POPCNT ueber einen flachen `u64`-Slab; asymmetrisches int8-Rescore (Anfrage `i16`, AVX2 `madd`). Keine Allokation im Suchpfad. |
| `graph` | CSR-Graph, 8 Byte je Kanteneintrag (`ersetzt` vorwaerts/rueckwaerts, `widerspricht`, `verwandt`), 2-Hop-Traversal, Konflikt-Invalidierung mit Epochen-Stempel. |
| `filter` | Xor8 (statisch) und geblockter Bloom-Filter (einfuegbar), O(1). |
| `simd` | Laufzeit-Erkennung (`popcnt`, `avx2`) mit portablem Fallback; alle Stufen liefern dieselben Ganzzahlen. |
| `detmath` | Plattformfeste `ln`/`exp`/`pow` (vorher `cortex_engine::detmath`, dort weiter re-exportiert). |
| `synth` | Reproduzierbare Testdaten (fester Seed). |

```bash
cd cortex-rs
cargo test -p cortex-index                                   # Unit-Tests, Allokations-Beweis
cargo test --release -p cortex-index -- --ignored --nocapture # Messlaeufe (~90 s)
```

## Messung

Release-Build, ein Thread, Intel Xeon @ 2,10 GHz (4 vCPU, Cloud-VM, Ubuntu 24.04),
Befehl wie oben. Synthetische Daten mit festem Seed (`tests/bench.rs`).

| Baustein | Daten | Ergebnis |
|---|---|---|
| BM25+ Top-10, Inhaltswort-Anfragen (alle Terme df/N < 5 %) | 100 000 Dokumente, avgdl 110, 8,5 Mio. Postings, 1,37 Byte/Posting | p50 27,7 µs, p99 230 µs |
| BM25+ Top-10, Terme aus Dokumenten gezogen (inkl. Stoppwort-artiger Terme) | dieselben, 2 000 Anfragen | p50 132 µs, **p99 1 321 µs** (Ziel < 1 ms verfehlt, siehe unten) |
| Exaktheit BM25+ | 4 000 Anfragen, alle Strategien | Top-10 bitgleich zum erschoepfenden Lauf |
| Vektor Recall@10 gegen Float32 | A: 84 000 x 384, latente Struktur (32 Dim.) | C=512: 0,991, p50 348 µs, p99 399 µs |
| Vektor Recall@10 gegen Float32 | B: 84 000 x 384, 1 000 isotrope Cluster | C=512: 0,487; C=8192: 0,929, p99 846 µs |
| CSR 2-Hop | 100 000 Knoten, 400 000 Kanten | p50 6,2 µs, p99 22,9 µs (717 Knoten erreicht) |
| Konflikt-Invalidierung (10 Treffer) | derselbe Graph | p50 0,83 µs, p99 1,40 µs |
| Xor8 | 100 000 Schluessel, 9,84 Bit/Schluessel | Falsch-Positiv 0,391 % (10 Mio. Proben), 3 ns/Abfrage |
| Bloom (K=7, 10 Bit/Schluessel) | dieselben | Falsch-Positiv 0,965 %, 12 ns/Abfrage |

**Grenzen (ehrlich):** Besteht eine Anfrage nur aus Termen, die in 40-99 % aller
Dokumente stehen, muessen ~360 000 Postings dekodiert und bewertet werden; das
kostet 2-3 ms (langsamste Anfrage 2,9 ms). Block-Maxima helfen dort kaum, weil
jeder Term in fast jedem Block ein Dokument mit hohem tf hat. Eine Stoppwort-
Liste vor dem Index loest das; vektorisiertes Dekodieren waere der naechste
Schritt im Kern. Auf Datensatz B ist der 1-Bit-Prefilter schwach (Platz 2..10
sind dort fast Gleichstaende); echte Embeddings liegen naeher an A, das ist
aber hier nicht mit echten Embeddings gemessen.
