//! Spellings that look the same and are the same word. "ü" exists as one character and as "u" with a combining
//! diaeresis (macOS file names); Arabic and Hebrew write vowel signs only sometimes. Same tables as `cortex-ltr`.
//!
//! The table holds the canonical compositions (Unicode NFC) of lower-case Latin, Greek, Cyrillic and Arabic letters and
//! of kana. Decomposed Hangul is missing. It is constant and stays in flash.

/// Belongs to the word, neither splits it nor counts: combining marks, Hebrew and Arabic vowel signs, kashida, soft
/// hyphen, direction marks and joiners.
pub(crate) fn silent(c: char) -> bool {
    matches!(
        c as u32,
        0xad | 0x300..=0x36f
            | 0x591..=0x5bd | 0x5bf | 0x5c1 | 0x5c2 | 0x5c4 | 0x5c5 | 0x5c7
            | 0x610..=0x61a | 0x61c | 0x640 | 0x64b..=0x65f | 0x670 | 0x6d6..=0x6dc | 0x6df..=0x6e4 | 0x6e7 | 0x6e8 | 0x6ea..=0x6ed
            | 0x200d..=0x200f | 0x202a..=0x202e | 0x2060 | 0x2066..=0x2069 | 0x3099 | 0x309a | 0xfe00..=0xfe0f | 0xfeff
    )
}

/// Part of the word and tells words apart, although Unicode does not call it a letter: virama and nukta of Indic
/// scripts, tone marks of Thai and Lao.
pub(crate) fn joins(c: char) -> bool {
    matches!(
        c as u32,
        0x93c | 0x94d | 0x9bc | 0x9cd | 0xa3c | 0xa4d | 0xabc | 0xacd | 0xb3c | 0xb4d | 0xbcd | 0xc4d | 0xcbc | 0xccd
            | 0xd4d | 0xdca | 0xe47..=0xe4e | 0xec8..=0xecc
    )
}

/// The letter made of `base` (lower case) and `mark`, if it exists as one character.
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
