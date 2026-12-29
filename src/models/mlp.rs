//! Character-level MLP shared by the names and Shakespeare trainers.

use burn::{
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    prelude::*,
};

pub(super) const EMBED: usize = 10; // numbers used to describe one character
const HIDDEN: usize = 200;
const LAYERS: usize = 2; // how many hidden layers

#[derive(Module, Debug)]
pub(crate) struct Mlp<B: Backend> {
    pub(super) embedding: Embedding<B>,
    hidden: Vec<Linear<B>>,
    output: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    pub(crate) fn new(vocab: usize, context: usize, device: &B::Device) -> Self {
        let mut hidden = vec![LinearConfig::new(context * EMBED, HIDDEN).init(device)];
        for _ in 1..LAYERS {
            hidden.push(LinearConfig::new(HIDDEN, HIDDEN).init(device));
        }
        Self {
            embedding: EmbeddingConfig::new(vocab, EMBED).init(device),
            hidden,
            output: LinearConfig::new(HIDDEN, vocab).init(device),
        }
    }

    /// Returns one unnormalised score (logit) per possible next character.
    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let x = self.embedding.forward(x); // [batch, context, EMBED]
        self.forward_embedded(x)
    }

    pub(super) fn forward_embedded(&self, x: Tensor<B, 3>) -> Tensor<B, 2> {
        let mut x = x.flatten::<2>(1, 2);
        for layer in &self.hidden {
            x = layer.forward(x).tanh();
        }
        self.output.forward(x) // [batch, vocab]
    }
}
