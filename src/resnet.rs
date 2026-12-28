//! Causal character-level ResNet.
use burn::{
    nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig},
    prelude::*,
    tensor::activation,
};
pub const CONTEXT: usize = 1 << LAYERS;
const HIDDEN: usize = 96; // width of the character vectors
const LAYERS: usize = 6;
#[derive(Module, Debug)]
struct Block<B: Backend> {
    norm: LayerNorm<B>,
    mix: Linear<B>,
    output: Linear<B>,
}

impl<B: Backend> Block<B> {
    fn forward(&self, x: Tensor<B, 3>, delay: usize) -> Tensor<B, 3> {
        let [batch, seq, width] = x.dims();
        let h = self.norm.forward(x.clone());
        // A two-tap causal convolution: mix each position with an earlier one.
        let padding = Tensor::zeros([batch, delay.min(seq), width], &h.device());
        let past = if delay >= seq {
            padding
        } else {
            Tensor::cat(vec![padding, h.clone().narrow(1, 0, seq - delay)], 1)
        };
        let hidden = self.mix.forward(Tensor::cat(vec![past, h], 2));
        x + self.output.forward(activation::relu(hidden))
    }
}

#[derive(Module, Debug)]
pub struct ResNet<B: Backend> {
    embedding: Embedding<B>,
    blocks: Vec<Block<B>>,
    norm: LayerNorm<B>,
    output: Linear<B>,
}

impl<B: Backend> ResNet<B> {
    pub fn new(vocab: usize, device: &B::Device) -> Self {
        let linear = |to| LinearConfig::new(HIDDEN, to).init(device);
        let norm = || LayerNormConfig::new(HIDDEN).init(device);
        let blocks = (0..LAYERS)
            .map(|_| Block {
                norm: norm(),
                mix: LinearConfig::new(2 * HIDDEN, HIDDEN).init(device),
                output: linear(HIDDEN),
            })
            .collect();
        Self {
            embedding: EmbeddingConfig::new(vocab, HIDDEN).init(device),
            blocks,
            norm: norm(),
            output: linear(vocab),
        }
    }

    pub fn forward(&self, x: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let mut x = self.embedding.forward(x);
        // Doubling the delay gives six blocks a 64-character context.
        for (i, block) in self.blocks.iter().enumerate() {
            x = block.forward(x, 1 << i);
        }
        self.output.forward(self.norm.forward(x))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Metal as Gpu;

    #[test]
    fn future_characters_do_not_change_prefix_scores() {
        let device = Default::default();
        let model = ResNet::<Gpu>::new(4, &device);
        let scores = |ids: &[i32]| {
            model.forward(Tensor::<Gpu, 1, Int>::from_ints(ids, &device).reshape([1, ids.len()]))
        };
        let prefix = scores(&[0, 1, 2]);
        let full = scores(&[0, 1, 2, 3, 0]);
        assert_eq!(full.dims(), [1, 5, 4]);
        let error = (prefix - full.narrow(1, 0, 3)).abs().max().into_scalar();
        assert!(error < 1e-4, "prefix changed by {error}");
    }
}
