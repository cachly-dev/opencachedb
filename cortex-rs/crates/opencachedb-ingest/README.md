# opencachedb-ingest (cortex-rs, openCacheDB)

Nimmt `usage_events` paketweise auf, macht sie sofort lesbar und verdichtet sie im Hintergrund zu Parquet, ein
Verzeichnis je Mandant. Python liest mit `TenantScope` aus `tools/opencachedb` (Regeln: `tools/opencachedb/ISOLATION.md`).

`cortex-rsd` schreibt damit ein Ereignis je Anfrage, wenn `CORTEX_OCDB_DIR` und `CORTEX_OCDB_EVENTS=1` gesetzt
sind; sonst nicht (Standard). Sicherung und Wiederherstellung: `opencachedb-backup`.

```rust
let ingestor = Ingestor::open(Path::new("/data"), Config::default())?;
let tenant = TenantId::new("team-a")?;                  // leer oder unzulässig: Fehler
let ticket = ingestor.submit(&tenant, events)?;         // wartet, wenn der Puffer voll ist
let commit = ticket.wait()?;                            // jetzt dauerhaft und sichtbar
let now = ingestor.snapshot(&tenant);                   // Speicher und Dateien, ohne Sperre
let hits = ingestor.scan(&tenant, &filter)?;            // nur passende Zeilen, unpassende Blöcke ungelesen
ingestor.expire(before_ms)?;                            // löscht Dateien, deren jüngste Zeile älter ist
ingestor.erase(&tenant)?;                               // löscht den Mandanten, auch aus dem WAL
```

## Der Weg eines Pakets

1. **Spalten.** Zeilen werden einmal in Arrow-Spalten kopiert. `submit_columns` nimmt fertige Spalten ohne Kopie.
2. **WAL.** Ein Thread schreibt alles, was gerade wartet, mit einem `writev` und bestätigt es mit einem
   `fdatasync` (Group Commit). `commit_window` lässt den fsync zusätzlich auf Schreiber warten, die gerade unterwegs
   sind; ein einzelner Schreiber wartet nie. Vorgabe ist 0, siehe [Messung](#commit-fenster). Im WAL stehen dieselben
   Spaltenpuffer wie im Hot-Tier, davor 16 Byte; das Format beschreibt `src/columns.rs`. Segmente sind vorbelegt und werden
   wiederverwendet: Überschreiben braucht einen kürzeren fsync als Anhängen.
3. **Hot-Tier.** Vor der Bestätigung kommt das Paket in den Snapshot. Er wird atomar ausgetauscht; Leser warten nie.
4. **Flush.** Ist ein Segment voll oder 5 s alt, wird es je Mandant zu `s<von>-<bis>.parquet`: sortiert nach `ts_ms`,
   Zstd, Dictionary, Minimum und Maximum je Row-Group, von `flush_threads` Threads zugleich. Mit einem Mandanten je Verzeichnis ist das die Ordnung
   `(tenant_id, ts)`.
5. **Verdichtung.** Benachbarte Dateien ähnlicher Größe werden zusammengelegt. Eine Datei mit weiterem Bereich
   ersetzt alle darin enthaltenen. Ein Manifest gibt es nicht, der Dateiname genügt. Ersetzte Dateien bleiben
   10 s liegen, damit laufende Abfragen fertig werden.

## Gefiltert lesen

`scan` nimmt einen Zeitbereich und wahlweise eine Untergrenze für eine Zahlenspalte (`Metric`).

* **Zone-Maps.** Minimum und Maximum je Block von 16.384 Zeilen stehen im Parquet-Fuß und werden beim Öffnen einmal
  gelesen. Blöcke, die nicht passen können, bleiben ungelesen. Das hilft bei der Zeit, weil Dateien nach ihr sortiert
  sind. Bei Werten ohne Ordnung, etwa Kosten, enthält fast jeder Block einen passenden, und nichts wird übersprungen.
  Blöcke von 65.536 Zeilen waren bei kurzen Zeitfenstern langsamer.
* **Block-Cache.** `block_cache_bytes` (64 MiB für alle Mandanten zusammen) hält entpackte Blöcke. Ein Zeitbereich
  daraus ist ein Ausschnitt derselben Puffer, ohne Kopie. mmap gibt es nicht: es bräuchte `unsafe`, und die Spalten sind
  gepackt, müssen also ohnehin durch den Dekompressor.
* **Mandanten.** Der Schlüssel im Cache nennt den Mandanten, beim Entpacken wird jede Zeile gegen ihn geprüft, und
  `erase` leert den Cache für ihn.

## Commit-Fenster

Das Fenster sollte mehr Pakete je fsync bündeln. **Ab vier Schreibern war es in jeder Messung langsamer**, und ein einzelner wartet nie:
Was während eines fsyncs ankommt, teilt sich ohnehin den nächsten, und die Platte schreibt mehr Bytes nicht umsonst.
Zahlen: `tools/opencachedb/bench/README.md`. Sinnvoll kann es auf Platten sein, deren fsync viel länger dauert als
das Kopieren; das ist nicht gemessen.

## Zusagen

| Zusage | Wie | Test |
|---|---|---|
| Ein Paket gehört genau einem Mandanten | der Mandant steht am Paket, nicht in der Zeile | `bad_tenants_are_refused`, `symlinks_are_refused` |
| Bestätigt heißt dauerhaft, genau einmal | fsync vor der Quittung; ein Segment verlässt das WAL erst nach seiner Datei | `kill_9_loses_and_doubles_nothing`, `random_kill_9_keeps_exactly_what_was_confirmed`, `many_writers_readers_erasers_and_merges_at_once` |
| Leser sehen nie eine halbe Datei | `.parquet.tmp`, fsync, umbenennen, Verzeichnis-fsync | `snapshots_stay_exact_while_segments_flush_and_merge` |
| Ein abgerissenes Ende schadet nicht, ein Schaden an Bestätigtem fällt auf | Marke, CRC32C und lückenlose Nummern | `a_torn_tail_is_cut_off`, `damage_to_confirmed_rows_is_an_error`, `a_missing_segment_is_an_error` |
| Ein gekipptes Bit hinter dem Bestätigten wird erkannt, abgeschnitten und gemeldet (`recovery()`) | CRC32C je Kopf und Paket | `a_flipped_bit_at_the_end_is_cut_and_reported` |
| Abgelaufenes verschwindet, Jüngeres bleibt | `expire`, höchstens `max_file_span` je Datei | `expired_files_go_and_recent_ones_stay` |
| Löschen lässt kein Byte zurück | auch die WAL-Segmente werden überschrieben | `erase_leaves_no_byte_behind_and_spares_the_neighbour` |
| Ein Filter lässt keine passende Zeile weg | ohne Angabe im Fuß gilt der ganze Wertebereich | `a_scan_skips_blocks_but_never_a_row` |
| Der Cache mischt keine Mandanten und behält nichts Gelöschtes | Mandant im Schlüssel, Prüfung unter der Sperre | `a_scan_sees_one_tenant_and_nothing_after_erase`, `a_scan_refuses_the_file_of_another_tenant`, `nothing_erased_gets_back_into_the_cache` |
| Löschen gilt ganz oder gar nicht, auch nach einem Absturz mittendrin | der Grabstein verlässt das WAL erst nach den Dateien | `an_erase_cut_off_while_deleting_files_is_finished_by_the_next_open` |
| Begrenzter Speicher | höchstens `queue_batches` offene Pakete und `max_tenants` Mandanten, Cache nach Bytes begrenzt; gelöschte werden vergessen; kleine Ausschnitte großer Puffer werden kopiert | `a_full_queue_pushes_back_and_returns_the_batch`, `tiny_batches_do_not_pile_up_in_memory`, `memory_descriptors_and_idle_cpu_stay_flat`, `the_number_of_tenants_is_limited_but_known_ones_go_on`, `a_small_slice_does_not_keep_a_large_buffer_alive` |
| Eine volle Platte hält an, statt zu beenden | Schreiben wird an derselben Stelle wiederholt, solange kein fsync gescheitert ist | `a_full_disk_is_retried_at_the_same_place` |
| Kein Paket kann das Schreiben für alle anhalten | `event` nur `query`, `recall`, `credit`; `query_hash` bis 128 Byte; `Config` darf keine Textspalte über 2 GiB erlauben | `the_event_column_takes_only_known_events`, `settings_that_could_overflow_a_column_are_refused` |
| Links führen nie zum Nachbarn | Verzeichnisse und Dateien werden vor jedem Schreiben, Lesen und Löschen geprüft, neue Dateien nie über einen Link angelegt | `erase_does_not_follow_a_link_to_the_neighbour`, `planted_links_do_not_redirect_writes`, `only_regular_files_are_opened` |

## Beschädigung

Segmente der Fassung 3 (`OCDBWAL3`) tragen CRC32C (Castagnoli) über Segmentkopf, Paketkopf und Inhalt. Fassung 2
(Arrow-IPC je Paket) und Fassung 1 (dazu CRC-32/IEEE) bleiben lesbar; Python (`hot.py`) liest alle drei. **Beim Umstieg
zuerst die Python-Leser erneuern:** ältere kennen Fassung 3 nicht und brechen mit einem Fehler ab. Aus demselben Grund
kann eine ältere Engine ein Ziel mit Segmenten der Fassung 3 nicht öffnen. Die Marke `durable` sagt, bis wohin bestätigt
wurde. Beim Öffnen gilt:

| Schaden | Folge |
|---|---|
| hinter der Marke (nie bestätigt) | abgeschnitten, `Ingestor::recovery()` nennt Segment und behaltene Bytes, der Daemon schreibt es ins Log |
| vor der Marke (bestätigt) | `Corrupt`: Öffnen schlägt fehl, nichts wird verändert |
| an der Marke selbst | `Corrupt`, statt still alles für unbestätigt zu halten |

Gemessen am 22.12.2026: 40 verschiedene Bits am Ende des WAL gekippt, zwei Mandanten. 40 von 40 erkannt und
abgeschnitten, **0 bestätigte Zeilen verloren**, danach ließ sich weiterschreiben. In einem kleinen Segment wird
außerdem jedes einzelne Bit gekippt.

## Grenzen

* Die Marke wird nicht eigens gesynct. Nach einem **Stromausfall** kann sie älter sein als die letzten Quittungen;
  ein Schaden genau in diesem Stück gilt dann als unbestätigt. Er wird abgeschnitten, aber gemeldet.

* **Den Ordner eines Mandanten von Hand zu löschen reicht nicht.** Seine Zeilen können noch im gemeinsamen WAL
  stehen. Dafür ist `erase` da.
* **Wer in das Ziel schreiben darf, muss vertrauenswürdig sein.** Zwischen Prüfung und Zugriff bleibt ein kurzes Fenster.
* Lässt sich der Ordner eines Mandanten nicht beschreiben, kommen die anderen noch dran, aber das Segment bleibt im WAL,
  und nach wenigen Segmenten stauen sich alle. Bestätigte Zeilen zu verwerfen wäre schlimmer; `background_error` nennt den Grund.
* Ein Schreiber je Zielverzeichnis; ein zweiter bekommt `Locked`.
* Keine Updates, kein Löschen einzelner Zeilen, keine Transaktion über mehrere Pakete.
* Das WAL belegt mindestens ein vorbelegtes Segment (16 MiB), auch bei wenigen Zeilen.
* `kill -9` ist getestet, ein Stromausfall nicht.
* Lässt sich eine Datei eines Mandanten nicht schreiben oder löschen (Rechte, fremder Ordner darin), warten alle:
  WAL-Segmente gehen der Reihe nach. `background_error` nennt den Grund, danach geht es von selbst weiter.
* `erase` lässt den leeren Ordner des Mandanten stehen, damit offene Leser weiterarbeiten.

Chaos- und Dauerläufe: `tests/chaos.rs`, `tests/endurance.rs` und `tools/opencachedb/tests/test_chaos.py`; die Dateien
nennen die Schalter für lange Läufe. Ergebnisse: `docs/internal/opencachedb-chaos-haertetest-2026-12-22.md`.

Messwerte: `tools/opencachedb/bench/README.md`.
