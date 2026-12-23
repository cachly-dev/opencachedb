//! Anfrage-Speicher: Trefferverhalten, LRU-Reihenfolge, strenge Trennung der Mandanten, feindliche Eingaben.

use cortex_ltr::qcache::{MAX_DIM, MAX_QUERY_BYTES, MAX_TENANT_BYTES};
use cortex_ltr::{CacheError, QueryCache};
use std::sync::Arc;

const D: usize = 4;

fn v(x: f32) -> Vec<f32> {
    vec![x; D]
}

#[test]
fn a_hit_skips_the_encoder_and_shares_the_vector() {
    let mut c = QueryCache::new(D, 8, 4).unwrap();
    let mut calls = 0;
    let a = c
        .get_or_embed("t", "wie lange gilt die Frist", |_| {
            calls += 1;
            Some(v(1.0))
        })
        .unwrap();
    let b = c
        .get_or_embed("t", "wie lange gilt die Frist", |_| {
            calls += 1;
            Some(v(9.0))
        })
        .unwrap();
    assert_eq!(calls, 1, "der zweite Aufruf darf den Encoder nicht rufen");
    assert!(Arc::ptr_eq(&a, &b), "ein Treffer teilt denselben Vektor");
    assert_eq!(&*b, &v(1.0)[..]);
    let s = c.stats();
    assert_eq!((s.hits, s.misses), (1, 1));
}

#[test]
fn the_oldest_entry_of_a_tenant_goes_first() {
    let mut c = QueryCache::new(D, 2, 4).unwrap();
    assert!(c.put("t", "a", &v(1.0)));
    assert!(c.put("t", "b", &v(2.0)));
    assert!(c.get("t", "a").is_some(), "a wird zuletzt benutzt");
    assert!(c.put("t", "c", &v(3.0)));
    assert_eq!(c.len("t"), 2);
    assert!(c.get("t", "b").is_none(), "b war am laengsten ungenutzt");
    assert!(c.get("t", "a").is_some());
    assert!(c.get("t", "c").is_some());
    // Ueberschreiben erneuert die Reihenfolge und den Wert, ohne dass etwas wegfaellt.
    assert!(c.put("t", "a", &v(7.0)));
    assert!(c.put("t", "d", &v(4.0)));
    assert_eq!(&*c.get("t", "a").unwrap(), &v(7.0)[..]);
    assert!(c.get("t", "c").is_none());
}

#[test]
fn tenants_never_see_or_evict_each_other() {
    let mut c = QueryCache::new(D, 3, 8).unwrap();
    assert!(c.put("b", "frage", &v(2.0)));
    assert!(c.put("a", "frage", &v(1.0)));
    assert_eq!(
        &*c.get("a", "frage").unwrap(),
        &v(1.0)[..],
        "gleicher Text, anderer Mandant, anderer Vektor"
    );
    assert_eq!(&*c.get("b", "frage").unwrap(), &v(2.0)[..]);
    assert!(c.get("c", "frage").is_none(), "ein dritter Mandant sieht nichts");

    // Mandant a flutet seinen Speicher: b behaelt jeden Eintrag.
    for i in 0..1000 {
        c.put("a", &format!("flut {i}"), &v(i as f32));
    }
    assert_eq!(c.len("a"), 3);
    assert_eq!(c.len("b"), 1);
    assert_eq!(&*c.get("b", "frage").unwrap(), &v(2.0)[..]);

    // Freigeben trifft nur den genannten Mandanten.
    assert!(c.forget("a"));
    assert!(!c.forget("a"));
    assert!(c.get("a", "frage").is_none());
    assert!(c.get("b", "frage").is_some());
}

#[test]
fn glued_names_do_not_collide() {
    let mut c = QueryCache::new(D, 4, 4).unwrap();
    assert!(c.put("a", "bc", &v(1.0)));
    assert!(c.put("ab", "c", &v(2.0)));
    assert!(c.put("a\0b", "c", &v(3.0)));
    assert_eq!(&*c.get("a", "bc").unwrap(), &v(1.0)[..]);
    assert_eq!(&*c.get("ab", "c").unwrap(), &v(2.0)[..]);
    assert_eq!(&*c.get("a\0b", "c").unwrap(), &v(3.0)[..]);
    assert!(c.get("a", "c").is_none());
    assert!(c.get("ab", "bc").is_none());
}

#[test]
fn a_full_tenant_table_refuses_new_tenants_and_evicts_nobody() {
    let mut c = QueryCache::new(D, 2, 2).unwrap();
    assert!(c.put("a", "q", &v(1.0)));
    assert!(c.put("b", "q", &v(2.0)));
    assert!(!c.put("c", "q", &v(3.0)), "dritter Mandant passt nicht");
    assert_eq!(c.tenants(), 2);
    assert!(c.get("a", "q").is_some() && c.get("b", "q").is_some());
    // Der Encoder-Weg liefert trotzdem ein Ergebnis, nur ungespeichert.
    let r = c.get_or_embed("c", "q", |_| Some(v(3.0))).unwrap();
    assert_eq!(&*r, &v(3.0)[..]);
    assert_eq!(c.len("c"), 0);
    // Nach der Freigabe ist der Platz wieder da.
    assert!(c.forget("a"));
    assert!(c.put("c", "q", &v(3.0)));
}

#[test]
fn hostile_input_is_rejected_and_never_stored() {
    let mut c = QueryCache::new(D, 4, 4).unwrap();
    assert!(!c.put("", "q", &v(1.0)), "leerer Mandant");
    assert!(
        !c.put(&"m".repeat(MAX_TENANT_BYTES + 1), "q", &v(1.0)),
        "zu langer Mandantenname"
    );
    assert!(
        c.put(&"m".repeat(MAX_TENANT_BYTES), "q", &v(1.0)),
        "genau an der Grenze passt"
    );
    assert!(c.forget(&"m".repeat(MAX_TENANT_BYTES)));
    assert!(!c.put("t", "q", &[1.0; D - 1]), "falsche Laenge");
    assert!(!c.put("t", "q", &[1.0; D + 1]), "falsche Laenge");
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut x = v(1.0);
        x[2] = bad;
        assert!(!c.put("t", "q", &x), "nicht endlich: {bad}");
    }
    let long = "x".repeat(MAX_QUERY_BYTES + 1);
    assert!(!c.put("t", &long, &v(1.0)));
    assert!(
        c.put("t", &"x".repeat(MAX_QUERY_BYTES), &v(1.0)),
        "genau an der Grenze passt"
    );
    assert!(c.get("", "q").is_none());
    assert_eq!(c.len("t"), 1, "nur die Frage an der Grenze liegt im Speicher");

    // Der Encoder liefert Muell: kein Ergebnis, kein Eintrag.
    assert!(c.get_or_embed("u", "q", |_| Some(vec![f32::NAN; D])).is_none());
    assert!(c.get_or_embed("u", "q", |_| Some(vec![1.0; D + 1])).is_none());
    assert!(c.get_or_embed("u", "q", |_| None).is_none());
    assert_eq!(c.len("u"), 0);
    // Eine zu lange Frage wird berechnet und zurueckgegeben, aber nicht gespeichert.
    let r = c.get_or_embed("u", &long, |_| Some(v(5.0))).unwrap();
    assert_eq!(&*r, &v(5.0)[..]);
    assert_eq!(c.len("u"), 0);
}

#[test]
fn memory_stays_inside_the_stated_bound() {
    let mut c = QueryCache::new(D, 5, 3).unwrap();
    assert_eq!(c.max_bytes(), 3 * (MAX_TENANT_BYTES + 5 * (D * 4 + MAX_QUERY_BYTES)));
    for t in 0..10 {
        for i in 0..100 {
            c.put(&format!("t{t}"), &format!("q{i}"), &v(i as f32));
        }
    }
    assert_eq!(c.tenants(), 3);
    for t in 0..3 {
        assert_eq!(c.len(&format!("t{t}")), 5);
    }
    assert_eq!(c.len("t9"), 0);
}

#[test]
fn bad_settings_are_rejected() {
    assert!(matches!(QueryCache::new(0, 1, 1), Err(CacheError::Invalid(_))));
    assert!(matches!(
        QueryCache::new(MAX_DIM + 1, 1, 1),
        Err(CacheError::Invalid(_))
    ));
    assert!(matches!(QueryCache::new(D, 0, 1), Err(CacheError::Invalid(_))));
    assert!(matches!(QueryCache::new(D, 1, 0), Err(CacheError::Invalid(_))));
    assert!(QueryCache::new(MAX_DIM, 1, 1).is_ok());
}
