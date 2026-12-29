//! Character transformer with one residual stream through both blocks.

use burn::{
    nn::{
        Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig,
        transformer::{TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput},
    },
    prelude::*,
};

const WIDTH: usize = 48;
const HEADS: usize = 4;
const BLOCKS: usize = 2;

#[derive(Module, Debug)]
pub(crate) struct Transformer<B: Backend> {
    token: Embedding<B>,
    position: Embedding<B>,
    blocks: TransformerEncoder<B>,
    norm: LayerNorm<B>,
    output: Linear<B>,
}

impl<B: Backend> Transformer<B> {
    pub(crate) fn new(vocab: usize, context: usize, device: &B::Device) -> Self {
        Self {
            token: EmbeddingConfig::new(vocab, WIDTH).init(device),
            position: EmbeddingConfig::new(context, WIDTH).init(device),
            blocks: TransformerEncoderConfig::new(WIDTH, 4 * WIDTH, HEADS, BLOCKS)
                .with_norm_first(true)
                .with_dropout(0.0)
                .init(device),
            norm: LayerNormConfig::new(WIDTH).init(device),
            output: LinearConfig::new(WIDTH, vocab).init(device),
        }
    }

    pub(crate) fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let [batch, context] = x.dims();
        let positions =
            Tensor::<B, 1, Int>::arange(0..context as i64, &x.device()).reshape([1, context]);
        let stream = self.token.forward(x) + self.position.forward(positions);

        // Each block adds attention(norm(x)), then MLP(norm(x)), back to x.
        // The entire window precedes our single target, so it needs no mask.
        let stream = self.blocks.forward(TransformerEncoderInput::new(stream));
        let last = stream.narrow(1, context - 1, 1).reshape([batch, WIDTH]);
        self.output.forward(self.norm.forward(last))
    }
}
