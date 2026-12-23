//! Splits text into words like `cortex-ltr`: no stop words, no stemmer, no fixed language. Hashes have 32 instead of
//! 64 bits, because the ESP32-C6 multiplies 32 bits at a time.

use crate::marks::{compose, joins, silent};

/// Characters of the prefix that stands for inflected forms.
const PREFIX: usize = 5;
const FNV: u32 = 0x811c_9dc5;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Word {
    pub hash: u32,
    pub prefix: u32,
    /// Capitalised and not at the start of a sentence.
    pub proper: bool,
    pub number: bool,
}

pub(crate) fn mix(h: u32, x: u32) -> u32 {
    (h ^ x).wrapping_mul(0x0100_0193)
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30ff | 0x3400..=0x4dbf | 0x4e00..=0x9fff | 0xac00..=0xd7af)
}

enum Part {
    /// A lower-case letter or digit with its marks, and the character it came from.
    Letter(char, char),
    /// A character that ends a word.
    Break(char),
}

/// Reads letters so that equal-looking spellings give the same ones, see [`crate::marks`].
fn for_each_part(text: &str, mut f: impl FnMut(Part)) {
    // Held back, because a mark behind it can still change it.
    let mut last: Option<(char, char)> = None;
    for c in text.chars() {
        if !silent(c) && !c.is_alphanumeric() && !(joins(c) && last.is_some()) {
            if let Some((l, from)) = last.take() {
                f(Part::Letter(l, from));
            }
            f(Part::Break(c));
            continue;
        }
        for l in c.to_lowercase() {
            if silent(l) {
                if let Some((base, _)) = &mut last {
                    *base = compose(*base, l).unwrap_or(*base);
                }
                continue;
            }
            // The final sigma is the same letter; capitals do not know the difference.
            let next = (if l == 'ς' { 'σ' } else { l }, c);
            if let Some((l, from)) = last.replace(next) {
                f(Part::Letter(l, from));
            }
        }
    }
    if let Some((l, from)) = last {
        f(Part::Letter(l, from));
    }
}

/// Whether the text ends with a question mark, also an Arabic or a full-width one.
pub(crate) fn is_question(text: &str) -> bool {
    text.trim_end_matches(|c: char| c.is_whitespace() || silent(c))
        .ends_with(['?', '؟', '？'])
}

pub(crate) fn for_each_word(text: &str, mut f: impl FnMut(Word)) {
    let blank = Word {
        hash: FNV,
        prefix: FNV,
        ..Word::default()
    };
    let (mut w, mut len, mut start, mut single) = (blank, 0, true, false);
    let mut flush = |w: &mut Word, len: &mut usize, start: &mut bool| {
        if *len > 0 {
            w.proper &= !*start;
            f(*w);
            *start = false;
        }
        (*w, *len) = (blank, 0);
    };
    for_each_part(text, |p| match p {
        Part::Break(c) => {
            flush(&mut w, &mut len, &mut start);
            start |= matches!(c, '.' | '?' | '!' | ':' | '\n' | '؟' | '。' | '？' | '！');
        }
        Part::Letter(l, from) => {
            if single || is_cjk(from) {
                flush(&mut w, &mut len, &mut start);
            }
            single = is_cjk(from);
            if len == 0 {
                w.proper = from.is_uppercase();
            }
            w.number |= from.is_numeric();
            w.hash = mix(w.hash, l as u32);
            if len < PREFIX {
                w.prefix = mix(w.prefix, l as u32);
            }
            len += 1;
        }
    });
    flush(&mut w, &mut len, &mut start);
}

/// Hashes of all runs of three characters within words.
pub(crate) fn for_each_trigram(text: &str, mut f: impl FnMut(u32)) {
    let (mut last, mut len) = ([0u32; 2], 0);
    for_each_part(text, |p| {
        let Part::Letter(l, _) = p else {
            len = 0;
            return;
        };
        let l = l as u32;
        if len >= 2 {
            f(mix(mix(mix(FNV, last[0]), last[1]), l));
        }
        last = [last[1], l];
        len += 1;
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_prefix_numbers_and_cjk() {
        let mut a = [Word::default(); 8];
        let mut n = 0;
        for_each_word("Paint painting PAINT 2023 Then Anna. Berlin", |w| {
            a[n] = w;
            n += 1;
        });
        assert_eq!(n, 7);
        assert_eq!(a[0].hash, a[2].hash);
        assert_ne!(a[0].hash, a[1].hash);
        assert_eq!(a[0].prefix, a[1].prefix);
        assert!(a[3].number && !a[0].number);
        assert!(!a[0].proper && a[5].proper && !a[6].proper);
        for (text, words) in [("東京 x", 3), (" .!? ", 0), ("", 0)] {
            n = 0;
            for_each_word(text, |_| n += 1);
            assert_eq!(n, words, "{text}");
        }
    }

    #[test]
    fn trigrams_stay_within_words() {
        let mut n = 0;
        for_each_trigram("Watch ab cde", |_| n += 1);
        assert_eq!(n, 4);
    }
}
