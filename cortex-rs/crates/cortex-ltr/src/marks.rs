//! Schreibweisen, die gleich aussehen und dasselbe Wort sind. "ü" gibt es als ein Zeichen und als "u" mit
//! kombinierendem Trema (so liefert macOS Dateinamen); Arabisch und Hebraeisch schreiben Vokalzeichen nur manchmal.
//!
//! Die Tabelle enthaelt die kanonischen Zusammensetzungen (Unicode, NFC) der Kleinbuchstaben fuer Latein, Griechisch,
//! Kyrillisch und Arabisch sowie fuer Kana. Zerlegtes Hangul fehlt. Dieselbe Datei auf Englisch: `opencachedb-nano`.

/// Haengt am Wort, trennt es nicht und zaehlt nicht mit: kombinierende Zeichen, hebraeische und arabische Vokalzeichen,
/// Kaschida, weiches Trennzeichen, Richtungs- und Verbindungszeichen.
pub(crate) fn silent(c: char) -> bool {
    matches!(
        c as u32,
        0xad | 0x300..=0x36f
            | 0x591..=0x5bd | 0x5bf | 0x5c1 | 0x5c2 | 0x5c4 | 0x5c5 | 0x5c7
            | 0x610..=0x61a | 0x61c | 0x640 | 0x64b..=0x65f | 0x670 | 0x6d6..=0x6dc | 0x6df..=0x6e4 | 0x6e7 | 0x6e8 | 0x6ea..=0x6ed
            | 0x200d..=0x200f | 0x202a..=0x202e | 0x2060 | 0x2066..=0x2069 | 0x3099 | 0x309a | 0xfe00..=0xfe0f | 0xfeff
    )
}

/// Gehoert zum Wort und unterscheidet es, gilt in Unicode aber nicht als Buchstabe: Virama und Nukta indischer
/// Schriften, Tonzeichen in Thai und Lao.
pub(crate) fn joins(c: char) -> bool {
    matches!(
        c as u32,
        0x93c | 0x94d | 0x9bc | 0x9cd | 0xa3c | 0xa4d | 0xabc | 0xacd | 0xb3c | 0xb4d | 0xbcd | 0xc4d | 0xcbc | 0xccd
            | 0xd4d | 0xdca | 0xe47..=0xe4e | 0xec8..=0xecc
    )
}

/// Der Buchstabe aus `base` (klein) und `mark`, falls es ihn als ein Zeichen gibt.
pub(crate) fn compose(base: char, mark: char) -> Option<char> {
    let (_, pairs) = MARKS.iter().find(|m| m.0 == mark)?;
    let mut it = pairs.chars();
    while let (Some(b), Some(whole)) = (it.next(), it.next()) {
        if b == base {
            return Some(whole);
        }
    }
    None
}

#[rustfmt::skip]
const MARKS: &[(char, &str)] = &[
    ('\u{300}', "aàeèiìnǹoòuùwẁyỳâầêềôồüǜăằēḕōṑơờưừеѐиѝ"),
    ('\u{301}', "aácćeégǵiíkḱlĺmḿnńoópṕrŕsśuúwẃyýzź¨΅âấåǻæǽçḉêếïḯôốõṍøǿüǘăắēḗōṓũṹơớưứαάεέηήιίοόυύωώϊΐϋΰϒϓгѓкќ"),
    ('\u{302}', "aâcĉeêgĝhĥiîjĵoôsŝuûwŵyŷzẑạậẹệọộ"),
    ('\u{303}', "aãeẽiĩnñoõuũvṽyỹâẫêễôỗăẵơỡưữ"),
    ('\u{304}', "aāeēgḡiīoōuūyȳäǟæǣõȭöȫüǖǫǭȧǡȯȱиӣуӯḷḹṛṝ"),
    ('\u{306}', "aăeĕgğiĭoŏuŭȩḝаӑеӗжӂийуўạặ"),
    ('\u{307}', "aȧbḃcċdḋeėfḟgġhḣmṁnṅoȯpṗrṙsṡtṫwẇxẋyẏzżśṥšṧſẛṣṩ"),
    ('\u{308}', "aäeëhḧiïoötẗuüwẅxẍyÿõṏūṻιϊυϋϒϔаӓеёжӝзӟиӥоӧуӱчӵыӹэӭіїәӛөӫ"),
    ('\u{309}', "aảeẻiỉoỏuủyỷâẩêểôổăẳơởưử"),
    ('\u{30a}', "aåuůwẘyẙ"),
    ('\u{30b}', "oőuűуӳ"),
    ('\u{30c}', "aǎcčdďeěgǧhȟiǐjǰkǩlľnňoǒrřsštťuǔzžüǚʒǯ"),
    ('\u{30f}', "aȁeȅiȉoȍrȑuȕѵѷ"),
    ('\u{311}', "aȃeȇiȋoȏrȓuȗ"),
    ('\u{31b}', "oơuư"),
    ('\u{323}', "aạbḅdḍeẹhḥiịkḳlḷmṃnṇoọrṛsṣtṭuụvṿwẉyỵzẓơợưự"),
    ('\u{324}', "uṳ"),
    ('\u{325}', "aḁ"),
    ('\u{326}', "sștț"),
    ('\u{327}', "cçdḑeȩgģhḩkķlļnņrŗsştţ"),
    ('\u{328}', "aąeęiįoǫuų"),
    ('\u{32d}', "dḓeḙlḽnṋtṱuṷ"),
    ('\u{32e}', "hḫ"),
    ('\u{330}', "eḛiḭuṵ"),
    ('\u{331}', "bḇdḏhẖkḵlḻnṉrṟtṯzẕ"),
    ('\u{653}', "اآ"),
    ('\u{654}', "اأوؤيئہۂےۓەۀ"),
    ('\u{655}', "اإ"),
    ('\u{3099}', "うゔかがきぎくぐけげこごさざしじすずせぜそぞただちぢつづてでとどはばひびふぶへべほぼゝゞウヴカガキギクグケゲコゴサザシジスズセゼソゾタダチヂツヅテデトドハバヒビフブヘベホボワヷヰヸヱヹヲヺヽヾ"),
    ('\u{309a}', "はぱひぴふぷへぺほぽハパヒピフプヘペホポ"),
];
