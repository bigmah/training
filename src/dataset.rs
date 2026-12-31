use crate::{
    tokenizer::{self, Tokenizer},
    utils::weights,
};
use rand::{rngs::StdRng, seq::SliceRandom};
use std::error::Error;

fn split_points(len: usize) -> (usize, usize) {
    (len * 8 / 10, len * 9 / 10)
}

// Split whole names before joining them so a name never straddles two sets.
fn name_texts(names: &[&str]) -> [String; 3] {
    let (a, b) = split_points(names.len());
    [&names[..a], &names[a..b], &names[b..]].map(|set| format!("\n{}\n", set.join("\n")))
}

/// The dataset's text, split into training, validation and test sets.
fn texts(name: &str, rng: &mut StdRng) -> std::io::Result<[String; 3]> {
    if name == "names" {
        let text = std::fs::read_to_string("names.txt")?;
        let mut names: Vec<_> = text.lines().collect();
        names.shuffle(rng);
        Ok(name_texts(&names))
    } else {
        let text = std::fs::read_to_string("input.txt")?;
        let (a, b) = split_points(text.chars().count());
        let byte = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(i, _)| i);
        let (a, b) = (byte(a), byte(b));
        Ok([&text[..a], &text[a..b], &text[b..]].map(str::to_string))
    }
}

pub struct Dataset {
    pub tokenizer: Tokenizer,
    pub sets: [Vec<i32>; 3],
    /// How many characters each set has, to compare losses across tokenizers.
    pub chars: [usize; 3],
}

impl Dataset {
    /// `kind` is `chars` or `bpe<vocab size>`. A BPE tokenizer is trained on the training
    /// set the first time and saved beside the weights, then loaded from there.
    pub fn load(name: &str, kind: &str, rng: &mut StdRng) -> Result<Self, Box<dyn Error>> {
        let texts = texts(name, rng)?;
        let tokenizer = match tokenizer::bpe_size(kind) {
            None => Tokenizer::chars(&texts.concat()),
            Some(size) => Tokenizer::bpe(&texts[0], size, &weights::tokenizer_path(name, kind))?,
        };
        let sets = texts.each_ref().map(|text| tokenizer.encode(text));
        let chars = texts.each_ref().map(|text| text.chars().count());
        Ok(Self {
            tokenizer,
            sets,
            chars,
        })
    }

    /// Shows how the tokenizer cuts up the text.
    pub fn describe(&self) {
        let tokenizer = &self.tokenizer;
        println!("{} tokens in the vocabulary\n", tokenizer.len());
        for (set, name) in ["train", "val", "test"].iter().enumerate() {
            let tokens = self.sets[set].len();
            let per_token = self.chars[set] as f32 / tokens as f32;
            println!("{name:<5}  {tokens:>9} tokens  {per_token:.2} characters per token");
        }
        let piece = |id: i32| tokenizer.decode(&[id]).escape_debug().to_string();
        let pieces: Vec<_> = self.sets[1].iter().take(60).map(|&id| piece(id)).collect();
        println!(
            "\nThe start of the validation set, cut into tokens:\n{}",
            pieces.join("|")
        );
        let newest: Vec<_> = (tokenizer.len().saturating_sub(20)..tokenizer.len())
            .map(|id| format!("{:?}", tokenizer.decode(&[id as i32])))
            .collect();
        println!("\nThe newest tokens: {}", newest.join(" "));
    }
}

#[test]
fn names_are_split_before_encoding() {
    let names = ["a", "a", "a", "a", "a", "a", "a", "a", "bb", "ccc"];
    let [_, val, test] = name_texts(&names);
    assert_eq!(val, "\nbb\n");
    assert_eq!(test, "\nccc\n");
}
