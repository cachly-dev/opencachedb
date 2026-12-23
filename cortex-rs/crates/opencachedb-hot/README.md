# opencachedb-hot (cortex-rs, openCacheDB)

Einzelzugriff, Upsert und Löschen je `(tenant_id, record_id)`, ohne SQL. Auswertungen lesen dieselben Zeilen
aus Parquet, mit `TenantScope` aus `tools/opencachedb`.

Opt-in: `cortex-rsd` hängt hiervon nicht ab. **Noch nicht mit dem Daemon verdrahtet.**

```rust
let store = HotStore::open(Path::new("/data"), Config::default())?;
let tenant = TenantId::new("team-a")?;                  // leer oder unzulässig: Fehler
store.put(&tenant, "r1", &event)?;                      // jetzt dauerhaft und sichtbar
let row = store.get(&tenant, "r1");                     // nur Speicher, keine Datei
store.delete(&tenant, "r1")?;                           // Tombstone
store.compact(&tenant)?;                                // eine Datei, ohne alte Fassungen
```

Python: `pip install ./cortex-rs/crates/opencachedb-py`, dann `opencachedb.store.Store`.

## Aufbau

| Modul | Aufgabe |
|---|---|
| `index.rs` | Punkt-Index: 256 Scherben mit je einer Lese-Schreib-Sperre |
| `wal.rs` | Änderungen, ein CRC-geprüfter Rahmen je fsync; gleichzeitige Aufrufer teilen sich einen, und bis zu `wal_lanes` fsyncs laufen zugleich |
| `table.rs` | Parquet-Tabelle `records`, eigenes Verzeichnis neben `usage_events` |
| `lib.rs` | `seq`-Vergabe, Reihenfolge, Umschreiben, Verdichten, Start |

Wer nur anhängt und keine Schlüssel braucht, schreibt mit `opencachedb-ingest` schneller. Beide dürfen dasselbe Ziel benutzen:
jeder hat sein eigenes WAL (`.records-wal` hier, `.wal` dort) und seine eigene Tabelle.

## WAL-Spuren

Das WAL besteht aus `wal_lanes` Dateien (Vorgabe 4, höchstens 16). Ist eine frei, schreibt der nächste Aufrufer sofort.
Sind alle beschäftigt, sammeln sich die Änderungen in einem Puffer und gehen gemeinsam auf die erste, die frei wird. Ein
fertiger Commit weckt nur die Aufrufer, deren Änderungen er enthält.

Zwischen den Spuren gibt es keine Reihenfolge. Es braucht keine: bestätigt wird erst nach dem eigenen fsync, und die
höchste `seq` gewinnt. Zusammen belegen die Dateien so viel vorab wie früher die eine. Das Format ist unverändert, die
Zahl der Spuren darf sich bei jedem Öffnen ändern.

Ein einzelner Schreiber gewinnt nichts. Messung, auch zu io_uring: `tools/opencachedb/bench/V05.md`.

## Zusagen

| Zusage | Wie | Test |
|---|---|---|
| Kein Zugriff über den Mandanten hinaus | beide Teile des Schlüssels gehen in Hash und Vergleich ein; es gibt keine Suche nur nach `record_id` | `an_entry_matches_only_its_own_pair`, `tenants_never_touch_each_other`, `test_store.py` |
| Bestätigt heißt dauerhaft und sichtbar | erst fsync, dann Index, dann Rückkehr | `a_confirmed_change_is_already_in_the_file`, `kill_9_loses_and_duplicates_nothing` |
| Die letzte Fassung gewinnt | jede Zeile trägt eine `seq`, die höchste gilt, auch beim Start und in SQL | `readers_never_go_back_in_time` |
| Gelöschtes kommt nicht zurück | Tombstones bleiben, bis das Verdichten die alten Fassungen ersetzt hat | `leftovers_of_an_interrupted_compaction_revive_nothing` |
| Beschädigung wird gemeldet | nur ein abgerissenes WAL-Ende je Spur wird übergangen, denn das hat niemand bestätigt bekommen | `a_torn_tail_is_ignored_and_damage_in_the_middle_is_reported`, `every_lane_may_have_a_torn_tail_but_no_damage_before_it` |
| Fällt eine Spur aus, wird auf keiner mehr bestätigt | ein Fehler gilt für das ganze WAL | `one_failed_lane_stops_them_all` |

## Versuch: Suchen und Ordnen im Speicher

Mit `--features experimental-storage-native-rerank` (im Standard aus) hängt ein Text an einer Zeile, und
`HotStore::search` ordnet die Texte eines Mandanten mit BM25+ und Ben v1. Texte sind **nicht dauerhaft**. Messung und
Grenzen: [`REPORT.md`](../../../bench/experimental-fusion-100x/REPORT.md).

## Speicher

Der Index hält **jede lebende Zeile** im Speicher. Das ist der Preis der schnellen Einzelzugriffe.

* Je Zeile: 11 Byte Kopf, `tenant_id`, `record_id` und gepackter Wert, dazu rund 34 Byte Verwaltung. Im Benchmark sind
  das zusammen 90 Byte, also **rund 86 MiB je Million Zeilen**.
* `max_index_bytes` (Standard 1 GiB, rund 12 Millionen solcher Zeilen) ist eine harte Grenze. Ist sie erreicht, scheitern
  neue Zeilen mit `IndexFull`, bevor etwas geschrieben ist. Verdrängt wird nichts: sonst hieße „nicht im Index“ nicht mehr
  „gibt es nicht“.
* Die Grenze zählt den Index, nicht den ganzen Prozess. Umschreiben und Verdichten brauchen kurz mehr; Verdichten hält alle
  Zeilen des Mandanten einmal entpackt.

## Grenzen

* **Ein Prozess je Ziel**, gesichert über `.lock`. Andere Prozesse lesen mit `TenantScope` den Stand des letzten `flush`.
* **Das Budget gilt für alle Mandanten zusammen.** Ein Mandant kann es allein füllen.
* **Verdichten läuft nur auf Aufruf.** Bis dahin wächst die Zahl der Dateien, und SQL wird langsamer.
* Nach dem Verdichten muss ein offener `TenantScope` neu geöffnet werden; seine Dateien sind weg.
* Pakete sind auf der Platte ganz oder gar nicht da, im Index erscheinen sie Zeile für Zeile.
* `put` ersetzt die ganze Zeile. Es gibt kein Ändern einzelner Felder und keine Transaktion über mehrere Aufrufe.
* Pakete bis 100 Zeilen (`always_wal_rows`) teilen sich das WAL. Größere werden je eine eigene Datei, sobald mehrere zugleich
  schreiben: das ist schneller, hinterlässt bis zum Verdichten aber viele Dateien.
* Wer die Grenze `max_wal_bytes` überschreitet, schreibt das WAL um und wartet so lange.
* Beim Öffnen wird der Index aus den Dateien neu gebaut; die Dauer steht in `tools/opencachedb/bench/POINT.md`.
* Nach einem fehlgeschlagenen WAL-Schreiben nimmt der Speicher nichts mehr an, bis er neu geöffnet wird.
* `kill -9` ist getestet, ein Stromausfall nicht.
