# cortex-store — persistente Zero-Copy-Speicherschicht

Ein Mandant (Brain) = ein Verzeichnis. Darin zwei Dateien:

| Datei | Inhalt | Zugriff |
|---|---|---|
| `vectors.slab` | Kopf + Chunks mit Structure-of-Arrays (Bitvektoren, int8, Skalen, Zeitspalten) | `mmap`, Seiten gehören dem Seitencache des Betriebssystems |
| `meta.redb` | bi-temporale Metadaten, inhaltsadressierte Nutzlasten | redb (ACID, MVCC, absturzsicher) |

```rust
use cortex_store::{Filter, Options, Query, Store, TopK, WriteBatch};

let mut s = Store::open_tenant(root, "inst-42", Options::new(384))?;
let mut b = WriteBatch::new();
b.put("user:city", b"Berlin", &vec384, /*valid_from*/ 100, /*recorded_at*/ 1);
s.apply(&b)?;                                   // atomar: Slab + redb

let q = Query::new(&query384);                  // einmal quantisieren
let (mut cand, mut out) = (TopK::new(100), TopK::new(10));
s.search(&q, Filter::Current, &mut cand, &mut out)?;   // allokiert nichts
s.close()?;
```

Dazu zwei **abgeleitete** Dateien, die jederzeit neu gebaut werden können:
`vectors.rbq` je Mandant (1-Bit-RaBitQ-Index) und `.brains.cxd` im
Wurzelverzeichnis (ein 512-Byte-Deskriptor je ruhendem Brain).

Abhängigkeiten (alle MIT oder Apache-2.0, reines Rust): `redb`, `memmap2`,
`ruzstd`, `sha2`. `unsafe` steht nur in `slab.rs` (Einblenden per mmap) und
`kernels.rs` (AVX2 nach Laufzeiterkennung), jeweils mit SAFETY-Kommentar, dazu
der zählende Allocator in `tests/common/alloc.rs`.

## Slab-Layout v1 (Vertrag für `cortex-index`)

Alle Zahlen **Little-Endian**. Der Test `slab::tests::layout_384_is_documented_value`
bricht, wenn sich eine der Zahlen unten ändert.

### Kopf (Bytes 0..4096)

| Offset | Typ | Feld |
|---:|---|---|
| 0 | `[u8; 8]` | Magic `CXSLAB01` |
| 8 | u32 | Version = 1 |
| 12 | u32 | Kopflänge = 4096 |
| 16 | u32 | `dim` |
| 20 | u32 | `chunk_rows` (Vielfaches von 64, Vorgabe 4096) |
| 24 | u32 | `bin_stride` = `ceil(dim / 64) * 8` |
| 28 | u32 | `i8_stride` = `ceil(dim / 64) * 64` |
| 32 | u64 | `chunk_bytes` |
| 40 | u64 | `off_i8` |
| 48 | u64 | `off_scale` |
| 56 | u64 | `off_valid_from` |
| 64 | u64 | `off_valid_until` |
| 72 | u32 | Zustand: 1 = sauber geschlossen, 2 = in Benutzung/abgebrochen |
| 80 | u64 | Zeilen beim letzten sauberen Schließen |
| 88 | u64 | angelegte Chunks |
| 96 | u64 | redb-Epoche beim letzten sauberen Schließen |
| 120 | u64 | Prüfsumme = erste 8 Bytes (LE) von SHA-256(Bytes 0..120) |
| 128..4096 | – | null |

Beim Öffnen geprüft: Magic, Version, Prüfsumme, dass die Offsets genau aus
`dim`/`chunk_rows` folgen, und dass die Datei mindestens `4096 + chunks *
chunk_bytes` lang ist. Jede Abweichung ist ein eigener Fehler
(`BadMagic`, `UnsupportedVersion`, `HeaderChecksum`, `Geometry`, `Truncated`).

### Chunk `c` (beginnt bei `4096 + c * chunk_bytes`)

Jede Spalte beginnt auf einer 64-Byte-Grenze (`align64`), jeder Chunk ist ein
Vielfaches von 4096 Bytes, also auch seitenausgerichtet. Zeile `r` liegt in
Chunk `r / chunk_rows` an Position `i = r % chunk_rows`. Die Zeilennummer ist die
Eintrags-ID.

| Spalte | Offset im Chunk | Breite je Zeile | Inhalt |
|---|---|---:|---|
| Bits | `0` | `bin_stride` | Bit `j` = `v[j] > 0`; Bit `j` in Byte `j/8`, Position `j%8` (LSB zuerst). Als `u64` LE gelesen: Wort `w`, Bit `j%64`. Auffüllbits = 0 |
| int8 | `off_i8 = align64(chunk_rows * bin_stride)` | `i8_stride` | `round(v[j] / scale)` als `i8`, Rest 0 |
| Skala | `off_scale = align64(off_i8 + chunk_rows * i8_stride)` | 4 | f32, `max |v| / 127` (0 bei Nullvektor) |
| `valid_from` | `off_valid_from = align64(off_scale + chunk_rows * 4)` | 8 | i64, inklusiv |
| `valid_until` | `off_valid_until = align64(off_valid_from + chunk_rows * 8)` | 8 | i64, exklusiv; `i64::MAX` = offen |

`chunk_bytes = align4096(off_valid_until + chunk_rows * 8)`.

Beispiel dim 384, 4096 Zeilen: `bin_stride` 48, `i8_stride` 384, `off_i8`
196 608, `off_scale` 1 769 472, `off_valid_from` 1 785 856, `off_valid_until`
1 818 624, `chunk_bytes` 1 851 392 (452 B je Zeile).

Zeilen ab der in redb bestätigten Zahl (`state.rows`) sind bedeutungslos.
`Store::chunks()` liefert die belegten Spalten als `&[u8]` direkt aus dem mmap.
`Store::read_i8(id, buf)` kopiert eine int8-Zeile per `pread` in einen Puffer des
Aufrufers, ohne die Abbildung resident zu machen (genutzt von `cortex-cascade`).

## RaBitQ-Index

```rust
s.build_rabitq()?;                               // neu, erweitern oder heilen
let q = s.rabitq_query(&query384)?;
let mut scratch = RabitqScratch::default();
let st = s.search_rabitq(&q, Filter::Current, RabitqParams::default(), &mut scratch, &mut out)?;
```

Herleitung von Kodierung, Schätzer und beiden Schranken: Moduldoku `src/rabitq.rs`.
Vektorzeilen im Slab ändern sich nach dem Commit nie; der Index über die ersten
`rows` Zeilen kann deshalb nicht veralten, nur zu kurz sein. Neuere Zeilen und
beschädigte Segmente laufen über int8: langsamer, aber richtig.

Speicher: `D/8 + 8` Byte je Vektor (56 / 104 / 136 bei 384 / 768 / 1024). Das sind
**nur die Codes**. Die Verfeinerung liest int8-Zeilen aus `vectors.slab`; die
berührten Seiten zählen zusätzlich im Seitencache des cgroups.

### RaBitQ-Datei v1 (`vectors.rbq`, Little-Endian)

| Offset | Typ | Feld |
|---:|---|---|
| 0 | `[u8; 8]` | Magic `CXRBQ001` |
| 8 | u32 | Version = 1 |
| 12 | u32 | `dim` |
| 16 | u32 | Zeilen je Segment = 1024 |
| 20 | u32 | Runden der Block-Hadamard-Rotation = 3 |
| 24 | u64 | Startwert der Vorzeichen |
| 32 | u64 | abgedeckte Zeilen |
| 40 | u64 | redb-Epoche beim Bau |
| 48 | u64 | Zeilen, aus denen der Schwerpunkt stammt |
| 56 | u32 | reserviert (0) |
| 60 | u32 | CRC-32 über alles vor den Segmenten ohne dieses Feld |
| 64 | je 8 | Tabelle: je Segment CRC-32 der Codes, CRC-32 der Quelle (int8 + Skala) |
| danach | `dim` × f32 | Schwerpunkt; lauter Nullen = keiner |
| `align64` | – | Segmente aus Blöcken zu 32 Vektoren |

Block: `D/8 * 32` Bytes Codes (Byte `b` aller 32 Vektoren nebeneinander), 32 × f32
`inv_a_sqrt_d`, 32 × f32 `gamma`. `D` = `dim`, aufgerundet auf ein Vielfaches von 128.

Der Schwerpunkt gilt nur für Einheitsvektoren. Ist eine Zeile keiner, wird ohne
ihn kodiert. Neu bestimmt wird er, wenn sich der Bestand vervierfacht hat.

| Schaden | Verhalten |
|---|---|
| Datei fehlt | Suche über int8 |
| Kopf/Tabelle falsch, abgeschnitten, länger als der Bestand | Datei wird gelöscht, Suche über int8 |
| Segment falsch | dieses Segment über int8, `RabitqStats::bad_segments`; `build_rabitq` heilt |
| int8-Quelle im Slab verändert | `scrub` meldet es; lokal nicht heilbar, neu einbetten |
| Absturz beim Bau | alte Datei gilt weiter (Hilfsdatei + `rename`) |

## Ruhende Brains

`BrainTable::rest` ergänzt den Index, schließt das Brain und schreibt den
Deskriptor; `BrainTable::wake` öffnet es wieder und hängt nicht vom Deskriptor ab.
`BrainTable::recover` gleicht die Tabelle mit den Verzeichnissen ab (Absturz,
Bitfehler, verwaiste Einträge). Layout: Moduldoku `src/descriptor.rs`.

`CgroupMemory` liest Grenze und Verbrauch (cgroup v2 und v1), `PageCacheBudget`
nennt die am längsten ungenutzten Brains, sobald wache Brains mehr Seitencache
belegen könnten als erlaubt. Der Tracker rechnet mit Dateigrößen (Obergrenze) und
gibt selbst keinen Seitencache frei.

### Messung

4 vCPU Xeon 2,1 GHz (AVX2, geteilte Cloud-VM, Zeiten schwanken um ±30 %), ein Thread,
fester Seed, `tests/rabitq_bench.rs`. "Echt" = 100 000 bge-small-Embeddings
englischer Wikipedia-Absätze (öffentlicher Datensatz `olmer/wiki_bge_small_en_embeddings`,
nicht im Repo; Aufruf im Kopf der Testdatei).

Recall@20 aus den 200 besten Codes, 20 000 × 384, 5 Startwerte (Mittel ± Standardabweichung):

| Verfahren (56 B je Vektor) | latent | Energie in einem Block | echt | Streuung Schätzfehler, echt |
|---|---:|---:|---:|---:|
| Block-Hadamard, 1 Runde | 0,997 ± 0,001 | 0,924 ± 0,004 | 0,826 ± 0,009 | 0,0281 |
| Block-Hadamard, 3 Runden | 0,997 ± 0,000 | 0,998 ± 0,000 | 0,837 ± 0,005 | 0,0267 |
| dichte Orthogonalmatrix | 0,997 ± 0,000 | 0,998 ± 0,001 | 0,833 ± 0,016 | 0,0275 |
| **3 Runden + Schwerpunkt (Index)** | 0,998 ± 0,000 | 0,998 ± 0,000 | **0,994 ± 0,002** | **0,0103** |
| int8, 52 Dimensionen, zentriert | 0,574 ± 0,019 | 0,617 ± 0,023 | 0,218 ± 0,025 | 0,0677 |

Suche über 100 000 Zeilen, k = 20 (p50, Recall@20 gegen exaktes f32):

| Daten | Hamming + int8, C = 1000 | RaBitQ, `eps` 3 | int8 über alle Zeilen |
|---|---:|---:|---:|
| echt, 384 | 2,09 ms / 0,936 | 1,39 ms / 0,944 | 4,17 ms / 0,954 |
| latent, 384 | 2,15 ms / 0,986 | 0,80 ms / 0,989 | 6,53 ms / 0,989 |
| latent, 768 | 3,01 ms / 0,995 | 1,29 ms / 0,995 | 12,87 ms / 0,995 |
| latent, 1024 | 3,54 ms / 0,994 | 1,29 ms / 0,994 | 18,17 ms / 0,994 |

Reiner Kern im Cache, je Vektor (384 Dim.): Hamming skalar 5,4 ns, Tabelle portabel
29,8 ns, Tabelle AVX2 1,7 ns, int8 AVX2 22,9 ns.

70 000 Deskriptoren: 35,84 MB im mmap, 1,05 MB Heap, Öffnen mit Prüfung aller Slots
52 ms. Ein offener Mandant kostet dagegen 66 KB Heap und zwei Dateihandles, 70 000
davon also rund 4,6 GB.

## Metadaten in redb

Bi-temporal: `valid_from`/`valid_until` (Gültigkeitszeit), `recorded_at`
(Transaktionszeit, vom Aufrufer gesetzt, keine Uhr im Speicher),
`superseded_by`. Eine neue Fassung desselben Schlüssels verdrängt die offene:
deren `valid_until` wird das neue `valid_from` (höchstens bis zu ihrem eigenen
`valid_from` zurück, dann ist ihr Intervall leer = Korrektur), `superseded_by`
zeigt auf die neue Fassung. Nichts wird gelöscht; `as_of(key, t)` und
`history(key)` lesen die Geschichte.

Nutzlasten sind inhaltsadressiert: Schlüssel = SHA-256 des Klartexts, gleicher
Inhalt = ein Blob mit Referenzzähler. Abgelegt mit Kennbyte: `1` + Zstd-Rahmen,
wenn das kleiner ist, sonst `0` + Klartext. Tabellen: siehe `src/meta.rs`.

## Absturzsicherheit

Reihenfolge je Batch: Kopf `dirty` → neue Zeilen hinter `state.rows` + msync/fsync
→ redb-Commit (`rows`, `epoch`, Einträge, Blobs) → `valid_until` verdrängter
Zeilen im Slab nachziehen. Sauberes Schließen schreibt `clean` + Zeilen +
Epoche. Beim Öffnen gilt der schnelle Weg nur, wenn der Kopf `clean` ist und
Zeilen und Epoche mit redb übereinstimmen; sonst schreibt die Reparatur die
Zeitspalten aus redb neu. Getestet mit Fehlerpunkten vor und nach dem Commit
und mit echtem `SIGKILL` eines schreibenden Kindprozesses (`tests/store.rs`).

## Tests und Benchmark

```bash
cargo test -p cortex-store
cargo test --release -p cortex-store -- --ignored --nocapture   # Benchmark, fester Seed
```

## Grenzen

* Ein Schreiber pro Mandant und Prozess (Dateisperre); Leser im selben Prozess über `&Store`.
* Kein Löschen/Verdichten des Slabs; `Store::compact` verdichtet nur `meta.redb`.
* Der Hamming-Scan ist skalar (`count_ones`), ohne Laufzeitwahl von POPCNT/AVX2;
  AVX2 gibt es für den RaBitQ-Scan und das int8-Skalarprodukt. Andere CPUs nehmen
  den portablen, deutlich langsameren Weg.
* `gamma` ist eine Streuung, keine Garantie: mit `eps = 3` darf im Mittel gut eine von
  1 000 Zeilen über ihrer Schranke liegen. Hart ist nur `RabitqQuery::numeric_error`.
* Auf den echten Embeddings erreicht die Suche bei 145 von 200 Anfragen den Deckel
  `max_refine = 2048` (`RabitqStats::truncated`): Recall@20 0,944 statt 0,954.
* RaBitQ für 2 bis 4096 Dimensionen; darüber bleibt es bei int8.
* Kurze Nutzlasten (~200 B) komprimiert Zstd ohne Wörterbuch nicht; sie bleiben roh.
