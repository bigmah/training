//! Block-sparse self-attention with a residual connection before the MLP.

use super::mlp::{EMBED, Mlp};
use burn::{
    nn::{Linear, LinearConfig},
    prelude::*,
    tensor::activation,
};

const BLOCK: usize = 4;

#[derive(Module, Debug)]
pub(crate) struct SparseAttention<B: Backend> {
    mlp: Mlp<B>,
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
}

impl<B: Backend> SparseAttention<B> {
    pub(crate) fn new(vocab: usize, context: usize, device: &B::Device) -> Self {
        assert_eq!(context % BLOCK, 0);
        let projection = LinearConfig::new(EMBED, EMBED).with_bias(false);
        Self {
            mlp: Mlp::new(vocab, context, device),
            query: projection.init(device),
            key: projection.init(device),
            value: projection.init(device),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let x = self.mlp.embedding.forward(x);
        let [batch, context, _] = x.dims();
        // Fold blocks into the batch so we never compute cross-block scores.
        let x = x.reshape([batch * (context / BLOCK), BLOCK, EMBED]);
        let q = self.query.forward(x.clone());
        let k = self.key.forward(x.clone());
        let v = self.value.forward(x.clone());

        // All positions precede the single target, so no causal mask is needed.
        let scores = q.matmul(k.transpose()) / (EMBED as f64).sqrt();
        let weights = activation::softmax(scores, 2);
        self.mlp
            .forward_embedded((x + weights.matmul(v)).reshape([batch, context, EMBED]))
    }
}
