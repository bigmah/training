//! Character-level RNN with a residual update at each time step.

use burn::{
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    prelude::*,
};

const EMBED: usize = 10;
const HIDDEN: usize = 200;

#[derive(Module, Debug)]
pub(crate) struct Rnn<B: Backend> {
    embedding: Embedding<B>,
    hidden: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> Rnn<B> {
    pub(crate) fn new(vocab: usize, device: &B::Device) -> Self {
        Self {
            embedding: EmbeddingConfig::new(vocab, EMBED).init(device),
            hidden: LinearConfig::new(HIDDEN + EMBED, HIDDEN).init(device),
            output: LinearConfig::new(HIDDEN, vocab).init(device),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let [batch, context] = x.dims();
        let mut h = Tensor::zeros([batch, HIDDEN], &x.device());
        let x = self.embedding.forward(x); // [batch, context, EMBED]
        // Reuse the same layer for every character in the window.
        for ch in x.chunk(context, 1) {
            let input = Tensor::cat(vec![h.clone(), ch.reshape([batch, EMBED])], 1);
            h = h + self.hidden.forward(input).tanh();
        }
        self.output.forward(h) // [batch, vocab]
    }
}
