//! Zerlegung in Woerter. Sprachneutral: keine Stoppwortliste, kein Stammformer. Beugung faengt das
//! Praefix-Merkmal auf (erste fuenf Zeichen), Fuellwoerter das IDF des Korpus.

use crate::marks::{compose, joins, silent};

/// Laenge des Praefixes in Zeichen.
const PREFIX: usize = 5;

pub struct Word {
    pub hash: u64,
    pub prefix: u64,
    /// Grossgeschrieben und nicht am Satzanfang (im Deutschen auch jedes Nomen).
    pub proper: bool,
    pub number: bool,
}

const FNV: u64 = 0xcbf2_9ce4_8422_2325;

fn mix(h: u64, c: char) -> u64 {
    (h ^ c as u64).wrapping_mul(0x0000_0100_0000_01b3)
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xac00..=0xd7af)
}

/// Das Wort, das gerade gelesen wird.
#[derive(Default)]
struct Open {
    hash: u64,
    prefix: u64,
    /// Gezaehlte Zeichen, ohne `last`.
    len: usize,
    /// Letztes Zeichen; ein kombinierendes Zeichen dahinter kann es noch aendern.
    last: Option<char>,
    upper: bool,
    number: bool,
}

impl Open {
    fn settle(&mut self) {
        if let Some(l) = self.last.take() {
            if self.len == 0 {
                (self.hash, self.prefix) = (FNV, FNV);
            }
            self.hash = mix(self.hash, l);
            if self.len < PREFIX {
                self.prefix = mix(self.prefix, l);
            }
            self.len += 1;
        }
    }

    fn mark(&mut self, m: char) {
        if let Some(l) = self.last {
            self.last = compose(l, m).or(self.last);
        }
    }
}

pub fn for_each_word(text: &str, mut f: impl FnMut(Word)) {
    let (mut w, mut start, mut single) = (Open::default(), true, false);
    let mut flush = |w: &mut Open, start: &mut bool| {
        w.settle();
        if w.len > 0 {
            f(Word {
                hash: w.hash,
                prefix: w.prefix,
                proper: w.upper && !*start,
                number: w.number,
            });
            *start = false;
        }
        *w = Open::default();
    };
    for c in text.chars() {
        if silent(c) {
            w.mark(c);
        } else if c.is_alphanumeric() || (joins(c) && w.last.is_some()) {
            if single || is_cjk(c) {
                flush(&mut w, &mut start);
            }
            single = is_cjk(c);
            if w.last.is_none() {
                w.upper = c.is_uppercase();
            }
            w.number |= c.is_numeric();
            for l in c.to_lowercase() {
                if silent(l) {
                    w.mark(l);
                } else {
                    w.settle();
                    // Das Schluss-Sigma ist derselbe Buchstabe; Grossschreibung kennt den Unterschied nicht.
                    w.last = Some(if l == 'ς' { 'σ' } else { l });
                }
            }
        } else {
            flush(&mut w, &mut start);
            start |= matches!(c, '.' | '?' | '!' | ':' | '\n' | '؟' | '。' | '？' | '！');
        }
    }
    flush(&mut w, &mut start);
}

/// Endet der Text auf ein Fragezeichen, auch auf ein arabisches oder ein breites?
pub fn is_question(text: &str) -> bool {
    text.trim_end_matches(|c: char| c.is_whitespace() || silent(c))
        .ends_with(['?', '؟', '？'])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(t: &str) -> Vec<Word> {
        let mut v = Vec::new();
        for_each_word(t, |w| v.push(w));
        v
    }

    #[test]
    fn case_prefix_numbers_and_cjk() {
        let a = words("Paint painting PAINT 2023 Then Anna");
        assert_eq!(a[0].hash, a[2].hash);
        assert_ne!(a[0].hash, a[1].hash);
        assert_eq!(a[0].prefix, a[1].prefix);
        assert!(a[3].number && !a[0].number);
        assert!(!a[0].proper && a[5].proper);
        assert_eq!(words("東京 x").len(), 3);
        // Zerlegtes Kana ist derselbe Buchstabe, und die Hashes heiler Texte sind die von Ben v1.
        assert_eq!(words("か\u{3099}")[0].hash, words("が")[0].hash);
        assert_eq!(words("aB")[0].hash, mix(mix(FNV, 'a'), 'b'));
        assert!(words(" .!? ").is_empty());
    }
}
