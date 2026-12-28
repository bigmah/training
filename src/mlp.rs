//! Character-level MLP shared by the names and Shakespeare trainers.

use burn::{
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    prelude::*,
};

const EMBED: usize = 10; // numbers used to describe one character
const HIDDEN: usize = 200;
const LAYERS: usize = 2; // how many hidden layers

#[derive(Module, Debug)]
pub(crate) struct Mlp<B: Backend> {
    residual: bool,
    embedding: Embedding<B>,
    hidden: Vec<Linear<B>>,
    output: Linear<B>,
}

impl<B: Backend> Mlp<B> {
    pub(crate) fn new(vocab: usize, context: usize, residual: bool, device: &B::Device) -> Self {
        let mut hidden = vec![LinearConfig::new(context * EMBED, HIDDEN).init(device)];
        for _ in 1..LAYERS {
            hidden.push(LinearConfig::new(HIDDEN, HIDDEN).init(device));
        }
        Self {
            residual,
            embedding: EmbeddingConfig::new(vocab, EMBED).init(device),
            hidden,
            output: LinearConfig::new(HIDDEN, vocab).init(device),
        }
    }

    /// Returns one unnormalised score (logit) per possible next character.
    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let x = self.embedding.forward(x); // [batch, context, EMBED]
        let flat = x.flatten::<2>(1, 2);
        // The first layer changes width, so only later layers can add their input back.
        let mut x = self.hidden[0].forward(flat).tanh();
        for layer in &self.hidden[1..] {
            let update = layer.forward(x.clone()).tanh();
            x = if self.residual { x + update } else { update };
        }
        self.output.forward(x) // [batch, vocab]
    }
}
