use rand::{rngs::StdRng, seq::SliceRandom};
/// Gives every distinct character in the text an id: its position in `chars`.
pub(crate) struct Vocab {
    pub(crate) chars: Vec<char>,
}

impl Vocab {
    pub(crate) fn new(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();
        Self { chars }
    }

    pub(crate) fn encode(&self, text: &str) -> Vec<i32> {
        text.chars()
            .map(|c| self.chars.binary_search(&c).unwrap() as i32)
            .collect()
    }
}
fn split_points(len: usize) -> (usize, usize) {
    (len * 8 / 10, len * 9 / 10)
}

// Split whole names before joining them so a name never straddles two sets.
fn name_sequences(names: &[&str], vocab: &Vocab) -> [Vec<i32>; 3] {
    let (a, b) = split_points(names.len());
    [&names[..a], &names[a..b], &names[b..]]
        .map(|set| vocab.encode(&format!("\n{}\n", set.join("\n"))))
}

pub struct Dataset {
    pub vocab: Vocab,
    pub sets: [Vec<i32>; 3],
}

impl Dataset {
    pub fn load(name: &str, rng: &mut StdRng) -> std::io::Result<Self> {
        let path = if name == "names" {
            "names.txt"
        } else {
            "input.txt"
        };
        let text = std::fs::read_to_string(path)?;
        let vocab = Vocab::new(&text);
        let sets = if name == "names" {
            let mut words: Vec<_> = text.lines().collect();
            words.shuffle(rng);
            name_sequences(&words, &vocab)
        } else {
            let mut train = vocab.encode(&text);
            let (a, b) = split_points(train.len());
            let test = train.split_off(b);
            let val = train.split_off(a);
            [train, val, test]
        };
        Ok(Self { vocab, sets })
    }
}
#[test]
fn names_are_split_before_encoding() {
    let names = ["a", "a", "a", "a", "a", "a", "a", "a", "bb", "ccc"];
    let vocab = Vocab::new("abc\n");
    let [_, val, test] = name_sequences(&names, &vocab);
    assert_eq!(val, vocab.encode("\nbb\n"));
    assert_eq!(test, vocab.encode("\nccc\n"));
}
