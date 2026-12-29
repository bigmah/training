//! Two-head self-attention with a residual connection before the MLP.

use super::mlp::{EMBED, Mlp};
use burn::{
    nn::{Linear, LinearConfig},
    prelude::*,
    tensor::activation,
};

const HEADS: usize = 2;
const WIDTH: usize = EMBED / HEADS;

#[derive(Module, Debug)]
pub(crate) struct MultiHead<B: Backend> {
    mlp: Mlp<B>,
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> MultiHead<B> {
    pub(crate) fn new(vocab: usize, context: usize, device: &B::Device) -> Self {
        let projection = LinearConfig::new(EMBED, EMBED).with_bias(false);
        Self {
            mlp: Mlp::new(vocab, context, device),
            query: projection.init(device),
            key: projection.init(device),
            value: projection.init(device),
            output: projection.init(device),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let x = self.mlp.embedding.forward(x);
        let [batch, context, _] = x.dims();
        let split = |y: Tensor<B, 3>| y.reshape([batch, context, HEADS, WIDTH]).swap_dims(1, 2);
        let q = split(self.query.forward(x.clone()));
        let k = split(self.key.forward(x.clone()));
        let v = split(self.value.forward(x.clone()));

        // Each head learns its own distribution over the context.
        let scores = q.matmul(k.transpose()) / (WIDTH as f64).sqrt();
        let heads = activation::softmax(scores, 3).matmul(v);
        let joined = heads.swap_dims(1, 2).reshape([batch, context, EMBED]);
        self.mlp.forward_embedded(x + self.output.forward(joined))
    }
}
