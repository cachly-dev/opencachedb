# opencachedb-x100 (Experiment)

openCacheDB mit einem Thread je Kern. **Kein Teil des Produkts:** nichts hängt davon ab, und das Dateiformat darf sich
jederzeit ändern. Messwerte, Verlauf und Grenzen: [`bench/experimental-ocdb-100x/REPORT.md`](../../../bench/experimental-ocdb-100x/REPORT.md).

Alles steht hinter dem Feature `experimental-ocdb-100x` und gibt es nur unter Linux. Ohne das Feature, unter macOS und
unter Windows ist das Crate leer.

```rust
let mut engine = Engine::open(Path::new("/data"), Config::default())?;    // eine Scherbe je Kern
Mesh::run(&mut engine, |core| {                                            // läuft auf jedem Kern
    core.out().put(1, key, Some(&value));                                  // 1 = Kennung, kommt mit der Antwort zurück
    while core.out().waiting() > 0 {
        core.poll(|out, token, reply| { /* Durable, Value, Error; `out` nimmt gleich die nächste Anfrage an */ });
    }
});
```

## Aufbau

| Modul | Aufgabe |
|---|---|
| `shard.rs` | eine Scherbe: Schreiben, Bestätigen, Prüfpunkt, Wiederherstellen |
| `index.rs` | Tabelle und Zeilen im Speicher, für genau einen Thread |
| `io.rs` | `O_DIRECT` mit io_uring (angemeldete Puffer und Dateien, wahlweise SQPOLL) oder `pwritev2` |
| `frame.rs` | Rahmen im WAL und in Prüfpunkten |
| `mesh.rs`, `spsc.rs` | ein Thread je Kern; Anfragen an andere Kerne reisen paketweise |
| `packed.rs`, `events.rs` | gepackte Spalten, gefiltert und summiert ohne Entpacken |

**Was geteilt wird.** Eine Scherbe hat weder Mutex noch Atomic und ist nicht `Sync`; der Compiler verhindert den Zugriff aus
zwei Threads. Gehört ein Schlüssel einem anderen Kern, geht die Anfrage durch einen Ring. Der braucht je *Paket* ein
Atomic auf jeder Seite, ohne `lock`-Befehl. Ganz ohne kommt nur aus, wer die Aufteilung kennt und selbst jeden Kern nach
seinen eigenen Schlüsseln fragt.

## Zusagen

| Zusage | Wie | Test |
|---|---|---|
| Bestätigt heißt dauerhaft und sichtbar | `RWF_DSYNC` je Rahmen, dann Index, dann Antwort, in der Reihenfolge der Rahmen | `nothing_is_visible_or_durable_before_all_earlier_frames_are` |
| `kill -9` verliert und erfindet nichts | Wiederholen bis zur ersten Lücke | `kill_9_loses_and_invents_nothing` |
| Ein Stromausfall auch nicht | `EXT4_IOC_SHUTDOWN` auf einem eigenen ext4, mit Gegenprobe; dazu ein Modell mit vertauschten und halben Schreibvorgängen | `power_loss_loses_and_invents_nothing`, `power_loss_with_reordered_and_torn_writes_keeps_every_confirmed_change` |
| Schaden an Bestätigtem wird gemeldet, nicht abgeschnitten | jeder Rahmen nennt, was vor ihm schon bestätigt war | `damage_to_confirmed_frames_is_reported_and_changes_nothing` |
| Der Prüfpunkt lässt keine Zeile aus, obwohl sich die Tabelle währenddessen ändert | Zeilen, die beim Löschen nachrücken, werden eigens gesichert | `a_walk_during_changes_misses_no_untouched_row` |
| Jeder Befehlssatz rechnet dasselbe | Vergleich mit einer einfachen Schleife für jede Bitbreite | `every_width_and_level_matches_a_plain_loop` |

## Grenzen

* **Jeder Kern dreht sich dauernd.** Auch ohne Arbeit ist die Maschine ausgelastet.
* **Wenige gleichzeitige Leser sind langsamer als im Bestand**, weil die meisten Schlüssel einem anderen Kern gehören.
* **Kein blockierendes `put` für beliebige Threads.** Anfragen stellt nur, wer selbst im Mesh läuft.
* **Kein Paket über mehrere Zeilen.** Jede Zeile gilt für sich; `put_batch` im Bestand gilt ganz oder gar nicht.
* **Kein Parquet.** SQL, Export und Sicherung lesen diese Daten nicht.
* **Gelöschtes bleibt liegen**, bis ein Prüfpunkt es ersetzt und das Segment überschrieben ist. Für eine Löschung nach
  DSGVO reicht das nicht.
* **Die Zahl der Scherben steht nach dem Anlegen fest.**
* **Der letzte Rahmen vor einem Absturz:** ist er beschädigt, lässt sich nicht erkennen, ob er schon bestätigt war. Er wird
  dann abgeschnitten, wie im Bestand. Mit `depth` über 1 gilt das für so viele Rahmen, wie zugleich unterwegs sein dürfen.
* **Ein fehlgeschlagener Prüfpunkt**, etwa auf einer vollen Platte, hält das Schreiben an, bis neu geöffnet wird.
* Links und fremde Dateien im Ziel prüft das Experiment nicht, anders als der Bestand.

## Prüfen

```bash
cd cortex-rs
cargo test   -p opencachedb-x100 --features experimental-ocdb-100x
cargo clippy -p opencachedb-x100 --all-targets --features experimental-ocdb-100x -- -D warnings
# Braucht root, mkfs.ext4 und ein Loop-Gerät:
cargo test   -p opencachedb-x100 --features experimental-ocdb-100x --test crash -- --ignored power_loss --nocapture
```

Die CI baut den Workspace ohne das Feature. Diese Tests laufen dort also **nicht**.
