//! Soft mixture of character MLPs, with one gate per context window.

use super::mlp::{EMBED, Mlp};
use burn::{
    nn::{Embedding, EmbeddingConfig, Linear, LinearConfig},
    prelude::*,
    tensor::activation,
};

const EXPERTS: usize = 3;

#[derive(Module, Debug)]
pub(crate) struct Moe<B: Backend> {
    embedding: Embedding<B>,
    gate: Linear<B>,
    experts: Vec<Mlp<B>>,
}

impl<B: Backend> Moe<B> {
    pub(crate) fn new(vocab: usize, context: usize, device: &B::Device) -> Self {
        Self {
            embedding: EmbeddingConfig::new(vocab, EMBED).init(device),
            gate: LinearConfig::new(context * EMBED, EXPERTS).init(device),
            experts: (0..EXPERTS)
                .map(|_| Mlp::new(vocab, context, device))
                .collect(),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let features = self.embedding.forward(x.clone()).flatten::<2>(1, 2);
        let weights = activation::softmax(self.gate.forward(features), 1);

        // Mix the experts' logits before the shared cross-entropy loss.
        let logits = self
            .experts
            .iter()
            .map(|expert| expert.forward(x.clone()))
            .collect();
        let logits = Tensor::stack::<3>(logits, 1);
        weights.unsqueeze_dim::<3>(1).matmul(logits).squeeze_dim(1)
    }
}
