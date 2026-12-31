//! Turns text into token ids and back: one id per character, or byte-pair encoding (BPE)
//! in the style of Karpathy's minbpe.

use serde_json::{Value, json};
use std::{cmp::Reverse, collections::HashMap, error::Error, path::Path};

/// The tokenizers the command line accepts: `chars`, or `bpe<vocab size>` like `bpe1000`.
pub(crate) fn is_valid(name: &str) -> bool {
    name == "chars" || bpe_size(name).is_some()
}

/// The vocabulary size in a name like `bpe1000`.
pub(crate) fn bpe_size(name: &str) -> Option<usize> {
    let size = name.strip_prefix("bpe")?.parse().ok()?;
    (BYTES as usize..=65_536).contains(&size).then_some(size)
}

pub(crate) enum Tokenizer {
    /// One id per distinct character: its position in the sorted list.
    Chars(Vec<char>),
    Bpe(Bpe),
}

impl Tokenizer {
    /// Gives every distinct character in `text` an id.
    pub(crate) fn chars(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();
        Self::Chars(chars)
    }

    /// Loads the BPE tokenizer saved at `path`, or trains one on `text` and saves it there.
    pub(crate) fn bpe(text: &str, size: usize, path: &Path) -> Result<Self, Box<dyn Error>> {
        if path.exists() {
            return Ok(Self::Bpe(Bpe::load(path)?));
        }
        println!("Training a {size}-token BPE tokenizer");
        let bpe = Bpe::train(text, size);
        bpe.save(path)?;
        println!("saved {}", path.display());
        Ok(Self::Bpe(bpe))
    }

    /// How many ids there are, so the size of the model's input and output.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Chars(chars) => chars.len(),
            Self::Bpe(bpe) => bpe.tokens.len(),
        }
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<i32> {
        match self {
            Self::Chars(chars) => text
                .chars()
                .map(|c| {
                    chars
                        .binary_search(&c)
                        .expect("a character not in the vocabulary") as i32
                })
                .collect(),
            Self::Bpe(bpe) => bpe.encode(text),
        }
    }

    pub(crate) fn decode(&self, ids: &[i32]) -> String {
        match self {
            Self::Chars(chars) => ids.iter().map(|&id| chars[id as usize]).collect(),
            Self::Bpe(bpe) => {
                let bytes: Vec<u8> = ids
                    .iter()
                    .flat_map(|&id| bpe.tokens[id as usize].iter().copied())
                    .collect();
                // A token can end partway through a multi-byte character.
                String::from_utf8_lossy(&bytes).into_owned()
            }
        }
    }
}

/// Every byte is a token, so any text can be encoded.
const BYTES: u32 = 256;

/// Byte-level BPE: starts from the 256 byte values and adds one token per learned merge.
pub(crate) struct Bpe {
    /// The pairs merged, in the order they were learned: merge `i` makes token `256 + i`.
    merges: Vec<(u32, u32)>,
    /// The token each pair merges into. Earlier merges have smaller ids, so this is also their rank.
    ranks: HashMap<(u32, u32), u32>,
    /// The bytes each token stands for.
    tokens: Vec<Vec<u8>>,
}

impl Bpe {
    fn from_merges(merges: Vec<(u32, u32)>) -> Result<Self, String> {
        let mut tokens: Vec<Vec<u8>> = (0..=255u8).map(|byte| vec![byte]).collect();
        let mut ranks = HashMap::new();
        for &(a, b) in &merges {
            let id = tokens.len() as u32;
            if a >= id || b >= id {
                return Err(format!("merge {id} uses a token that doesn't exist yet"));
            }
            tokens.push([&tokens[a as usize][..], &tokens[b as usize]].concat());
            ranks.insert((a, b), id);
        }
        Ok(Self {
            merges,
            ranks,
            tokens,
        })
    }

    /// Merges the most frequent pair of tokens in `text` until there are `vocab_size` tokens,
    /// or no pairs are left.
    pub(crate) fn train(text: &str, vocab_size: usize) -> Self {
        // Merges never cross chunks, so each distinct chunk is merged once and its pairs
        // counted as often as the chunk appears.
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for chunk in split(text) {
            *counts.entry(chunk).or_default() += 1;
        }
        let mut chunks: Vec<(Vec<u32>, usize)> = counts
            .into_iter()
            .map(|(chunk, count)| (chunk.bytes().map(u32::from).collect(), count))
            .collect();

        let mut merges = Vec::new();
        for id in BYTES..vocab_size as u32 {
            let mut pairs: HashMap<(u32, u32), usize> = HashMap::new();
            for (ids, count) in &chunks {
                for pair in ids.windows(2) {
                    *pairs.entry((pair[0], pair[1])).or_default() += count;
                }
            }
            // Ties go to the smallest pair, so the same text always gives the same tokenizer.
            let Some((pair, _)) = pairs
                .into_iter()
                .max_by_key(|&(pair, count)| (count, Reverse(pair)))
            else {
                break;
            };
            for (ids, _) in &mut chunks {
                *ids = merge(ids, pair, id);
            }
            chunks.retain(|(ids, _)| ids.len() > 1); // single tokens have no pairs left
            merges.push(pair);
        }
        Self::from_merges(merges).expect("merges are learned in order")
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();
        let mut ids = Vec::new();
        for chunk in split(text) {
            let chunk_ids = cache
                .entry(chunk)
                .or_insert_with(|| self.encode_chunk(chunk));
            ids.extend(chunk_ids.iter().map(|&id| id as i32));
        }
        ids
    }

    /// Applies the earliest-learned merge that fits, again and again, as training did.
    fn encode_chunk(&self, chunk: &str) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk.bytes().map(u32::from).collect();
        while let Some((pair, id)) = ids
            .windows(2)
            .filter_map(|pair| {
                let pair = (pair[0], pair[1]);
                self.ranks.get(&pair).map(|&id| (pair, id))
            })
            .min_by_key(|&(_, id)| id)
        {
            ids = merge(&ids, pair, id);
        }
        ids
    }

    fn save(&self, path: &Path) -> Result<(), Box<dyn Error>> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let merges: Vec<_> = self.merges.iter().map(|&(a, b)| [a, b]).collect();
        let file = json!({ "kind": "bpe", "merges": merges });
        std::fs::write(path, file.to_string())?;
        Ok(())
    }

    fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let bad = || format!("{} is not a BPE tokenizer", path.display());
        let file: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        let merges = file["merges"]
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|pair| match pair.as_array()?.as_slice() {
                [a, b] => Some((a.as_u64()? as u32, b.as_u64()? as u32)),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(bad)?;
        Ok(Self::from_merges(merges).map_err(|e| format!("{}: {e}", bad()))?)
    }
}

/// Replaces every occurrence of `pair` in `ids` with `id`, left to right.
fn merge(ids: &[u32], pair: (u32, u32), id: u32) -> Vec<u32> {
    let mut merged = Vec::with_capacity(ids.len());
    let mut i = 0;
    while i < ids.len() {
        if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
            merged.push(id);
            i += 2;
        } else {
            merged.push(ids[i]);
            i += 1;
        }
    }
    merged
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Digit,
    Space,
    Other,
}

/// `_` counts as a letter so identifiers like `snake_case` stay one chunk.
fn class(c: char) -> Class {
    if c.is_alphabetic() || c == '_' {
        Class::Letter
    } else if c.is_numeric() {
        Class::Digit
    } else if c.is_whitespace() {
        Class::Space
    } else {
        Class::Other
    }
}

/// Up to this many digits per chunk, so numbers don't each become their own token.
const MAX_DIGITS: usize = 3;

/// Cuts text into the chunks BPE merges within, so a token never spans two of them.
///
/// A chunk is a run of letters, of up to three digits, or of punctuation, each with at
/// most one space in front, or else a run of whitespace. So `"fn main() {"` becomes
/// `"fn"`, `" main"`, `"()"`, `" {"`. This is the place to tune the tokenizer for a kind
/// of text, such as Rust code.
pub(crate) fn split(text: &str) -> Vec<&str> {
    let char_at = |i: usize| text[i..].chars().next();
    // A space before a word goes with the word.
    let leads_word =
        |i: usize| char_at(i) == Some(' ') && char_at(i + 1).is_some_and(|c| !c.is_whitespace());

    let mut chunks = Vec::new();
    let mut i = 0;
    while let Some(c) = char_at(i) {
        let start = i;
        if c.is_whitespace() && !leads_word(i) {
            while let Some(c) = char_at(i).filter(|c| c.is_whitespace() && !leads_word(i)) {
                i += c.len_utf8();
            }
        } else {
            if c == ' ' {
                i += 1;
            }
            let run = class(char_at(i).unwrap());
            let mut length = 0;
            while let Some(c) = char_at(i)
                .filter(|&c| class(c) == run && !(run == Class::Digit && length == MAX_DIGITS))
            {
                i += c.len_utf8();
                length += 1;
            }
        }
        chunks.push(&text[start..i]);
    }
    chunks
}

#[test]
fn split_keeps_a_space_with_the_word_after_it() {
    let text = "Hello  world!\n\nsnake_case 12345 fn main() {";
    let chunks = split(text);
    let expected = [
        "Hello",
        " ",
        " world",
        "!",
        "\n\n",
        "snake_case",
        " 123",
        "45",
        " fn",
        " main",
        "()",
        " {",
    ];
    assert_eq!(chunks, expected);
    assert_eq!(chunks.concat(), text);
    assert_eq!(split("é 🦀\t\n"), ["é", " 🦀", "\t\n"]);
}

#[test]
fn bpe_merges_the_most_frequent_pair_first() {
    let bpe = Bpe::train("aaabdaaabac", 258);
    // "aa" appears four times; then "Za" and "ab" twice each, and the tie goes to "ab".
    assert_eq!(bpe.merges, [(97, 97), (97, 98)]);
    assert_eq!(bpe.encode("aaabdaaabac"), [256, 257, 100, 256, 257, 97, 99]);
    // It stops when nothing is left to merge.
    assert_eq!(Bpe::train("ab", 1000).tokens.len(), 257);
}

#[test]
fn bpe_round_trips_any_text_and_its_file() {
    let text = "fn main() {\n    println!(\"héllo, wörld 🦀\");\n}\n".repeat(20);
    let tokenizer = Tokenizer::Bpe(Bpe::train(&text, 300));
    let ids = tokenizer.encode(&text);
    assert!(ids.len() < text.len() / 3);
    assert_eq!(tokenizer.decode(&ids), text);
    let unseen = "let x: Vec<u8> = vec![1, 2, 3]; // ünïcödé";
    assert_eq!(tokenizer.decode(&tokenizer.encode(unseen)), unseen);

    let path = std::env::temp_dir().join(format!("makemore-bpe-{}.json", std::process::id()));
    let Tokenizer::Bpe(bpe) = &tokenizer else {
        unreachable!()
    };
    bpe.save(&path).unwrap();
    let loaded = Tokenizer::Bpe(Bpe::load(&path).unwrap());
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.encode(&text), ids);
}

#[test]
fn tokenizer_names() {
    assert!(is_valid("chars"));
    assert_eq!(bpe_size("bpe1000"), Some(1000));
    assert_eq!(bpe_size("bpe100"), None); // fewer than the 256 bytes
    assert!(!is_valid("bpe"));
}
