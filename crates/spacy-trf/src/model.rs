//! RoBERTa/BERT encoder forward pass on burn, mirroring
//! `curated_transformers.models.RobertaEncoder` (0.1.1) exactly, plus the
//! BERT variant (`curated_transformers.models.bert.BertEncoder`) used by the
//! wordpiece wheels:
//!
//! - embeddings: word + position + token-type, then LayerNorm
//!   (`BertEmbeddings`, no projection when widths match). Positions differ
//!   by family: RoBERTa uses GPT-2 cumsum positions offset by `padding_idx`
//!   (`RobertaEmbeddings._get_position_ids`); BERT uses plain
//!   `arange(seq_len)` rows (`BertEmbeddings._get_position_ids`) and zeros
//!   token-type ids (single zero row — both families). Select via
//!   [`PositionStyle`];
//! - post-LN `BertEncoderLayer`s (shared by both encoders): attention
//!   (packed QKV linear, scaled dot product with additive
//!   `-3.4028234663852886e38` masking) -> residual + LayerNorm -> FFN
//!   (Linear -> exact erf GELU -> Linear) -> residual + LayerNorm;
//! - no final LayerNorm (post-LN).
//!
//! Generic over the burn backend so the ndarray CPU backend can be swapped
//! for Metal/wgpu later without touching the math.

use burn::backend::ndarray::NdArrayDevice;
use burn::tensor::activation::softmax;
use burn::tensor::{Int, Tensor};
use burn::tensor::backend::Backend;

/// How position ids are derived from the padded id batch (the only encoder
/// difference between the RoBERTa and BERT embedding paths).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionStyle {
    /// RoBERTa: `cumsum(non_pad) * mask + padding_idx` over the batch
    /// (`RobertaEmbeddings._get_position_ids`).
    CumsumPadOffset,
    /// BERT: `arange(seq_len)` broadcast over the batch, pads keep their
    /// index (`BertEmbeddings._get_position_ids`; invisible behind the
    /// attention mask).
    Arange,
}

/// Encoder geometry (mirrors `RobertaConfig`/`BertConfig` defaults used by
/// en_core_web_trf / zh_core_web_trf / de_dep_news_trf / da_core_news_trf /
/// sl_core_news_trf 3.8.0).
#[derive(Debug, Clone)]
pub struct RobertaConfig {
    pub vocab_size: usize,
    pub embedding_width: usize,
    pub hidden_width: usize,
    pub intermediate_width: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    /// Longer inputs must be cut into windows before the encoder.
    pub model_max_length: usize,
    pub padding_idx: i64,
    pub type_vocab_size: usize,
    pub layer_norm_eps: f64,
    pub hidden_act: Activation,
    pub position_style: PositionStyle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    /// `torch.nn.GELU()` — exact erf GELU (en_core_web_trf uses this).
    Gelu,
    /// tanh approximation (`gelu_new`).
    GeluNew,
    Relu,
}

impl RobertaConfig {
    /// roberta-base as configured by en_core_web_trf 3.8.0
    /// (`[components.transformer.model]`).
    pub fn roberta_base() -> Self {
        RobertaConfig {
            vocab_size: 50265,
            embedding_width: 768,
            hidden_width: 768,
            intermediate_width: 3072,
            num_attention_heads: 12,
            num_hidden_layers: 12,
            max_position_embeddings: 514,
            model_max_length: 512,
            padding_idx: 1,
            type_vocab_size: 1,
            layer_norm_eps: 1e-5,
            hidden_act: Activation::Gelu,
            position_style: PositionStyle::CumsumPadOffset,
        }
    }

    /// XLM-RoBERTa base (multilingual trf models share the same encoder
    /// class; only vocab size and the piece encoder differ).
    pub fn xlmr_base() -> Self {
        RobertaConfig {
            vocab_size: 250002,
            ..RobertaConfig::roberta_base()
        }
    }

    /// XLM-R as configured by da_core_news_trf 3.8.0
    /// (`spacy-curated-transformers.XlmrTransformer.v1`): 50003
    /// SentencePiece-BPE pieces (`da50k_99995`, spp ids post-`xlmr_adapter`
    /// max 50003) padded to a 50005-row embedding table — the wheel's
    /// `[components.transformer.model]` vocab_size, matching the shipped
    /// state dict (`word_embeddings.weight: (50005, 768)`).
    pub fn xlmr_for_da() -> Self {
        RobertaConfig {
            vocab_size: 50005,
            ..RobertaConfig::xlmr_base()
        }
    }

    /// CamemBERT as configured by sl_core_news_trf 3.8.0
    /// (`spacy-curated-transformers.CamembertTransformer.v1`): 32000
    /// SentencePiece-BPE pieces (`sl_spm`, spp ids post-`camembert_adapter`
    /// max 32003) padded to a 32005-row embedding table. curated-transformers
    /// 0.1.1 builds CamemBERT on `RobertaConfig`/`RobertaEncoder`
    /// (`build_camembert_transformer_model_v1`), so the embedding path is the
    /// cumsum-position RoBERTa one with `padding_idx 1` (HF camembert:
    /// pad 1 / unk 3 / bos 5 / eos 6) — identical to XLM-R except vocab.
    pub fn camembert_for_sl() -> Self {
        RobertaConfig {
            vocab_size: 32005,
            ..RobertaConfig::xlmr_base()
        }
    }

    /// BERT base as configured by the wordpiece trf wheels 3.8.0
    /// (`spacy-curated-transformers.BertTransformer.v1`): `padding_idx 0`,
    /// `type_vocab_size 2` (zeros segment ids), and the wheels'
    /// `layer_norm_eps = 0.0` (NOT the HF 1e-12 — the spaCy config values
    /// are what the shipped model actually runs).
    fn bert_base(vocab_size: usize) -> Self {
        RobertaConfig {
            vocab_size,
            embedding_width: 768,
            hidden_width: 768,
            intermediate_width: 3072,
            num_attention_heads: 12,
            num_hidden_layers: 12,
            max_position_embeddings: 512,
            model_max_length: 512,
            padding_idx: 0,
            type_vocab_size: 2,
            layer_norm_eps: 0.0,
            hidden_act: Activation::Gelu,
            position_style: PositionStyle::Arange,
        }
    }

    /// `bert-base-chinese` (zh_core_web_trf 3.8.0).
    pub fn bert_base_chinese() -> Self {
        RobertaConfig::bert_base(21128)
    }

    /// `bert-base-german-cased` (de_dep_news_trf 3.8.0).
    pub fn bert_base_german_cased() -> Self {
        RobertaConfig::bert_base(30000)
    }
}

/// Weight lookup with clear errors (state-dict names of the curated
/// `CuratedTransformer` wrapper: `curated_encoder.<path>`).
struct WeightBag {
    tensors: Vec<crate::torchzip::TorchTensor>,
}

impl WeightBag {
    fn new(tensors: Vec<crate::torchzip::TorchTensor>) -> Self {
        WeightBag { tensors }
    }

    fn take(&mut self, name: &str) -> Result<crate::torchzip::TorchTensor, crate::Error> {
        let idx = self
            .tensors
            .iter()
            .position(|t| t.name == name)
            .ok_or_else(|| {
                let available: Vec<&str> =
                    self.tensors.iter().map(|t| t.name.as_str()).take(8).collect();
                crate::Error::BadModel(format!(
                    "state dict missing {name} (first available: {available:?})"
                ))
            })?;
        Ok(self.tensors.swap_remove(idx))
    }

    fn expect_empty(&self) -> Result<(), crate::Error> {
        if self.tensors.is_empty() {
            Ok(())
        } else {
            let names: Vec<&str> = self.tensors.iter().map(|t| t.name.as_str()).take(4).collect();
            Err(crate::Error::BadModel(format!(
                "state dict has {} unconsumed tensors, e.g. {names:?}",
                self.tensors.len()
            )))
        }
    }
}

fn weight_to_tensor<B: Backend>(
    t: crate::torchzip::TorchTensor,
    device: &B::Device,
) -> Tensor<B, 2> {
    let shape: [usize; 2] = [
        t.shape.first().copied().unwrap_or(0),
        t.shape.get(1).copied().unwrap_or(1),
    ];
    Tensor::<B, 2>::from_data(burn::tensor::TensorData::new(t.data, shape), device)
}

/// Transposed affine helper: torch stores Linear weight (out, in); we keep
/// (in, out) so the forward is `x.matmul(w) + b`.
fn transposed<B: Backend>(t: crate::torchzip::TorchTensor, device: &B::Device) -> Tensor<B, 2> {
    let w = weight_to_tensor::<B>(t, device);
    w.transpose()
}

/// One post-LN encoder layer.
pub struct EncoderLayer<B: Backend> {
    // mha.input: fused qkv Linear(hidden, 3*hidden)
    pub qkv_w: Tensor<B, 2>,
    pub qkv_b: Tensor<B, 2>, // (1, 3h)
    // mha.output
    pub attn_out_w: Tensor<B, 2>,
    pub attn_out_b: Tensor<B, 2>,
    pub ln1_g: Tensor<B, 1>,
    pub ln1_b: Tensor<B, 1>,
    // ffn
    pub ffn_in_w: Tensor<B, 2>,
    pub ffn_in_b: Tensor<B, 2>,
    pub ffn_out_w: Tensor<B, 2>,
    pub ffn_out_b: Tensor<B, 2>,
    pub ln2_g: Tensor<B, 1>,
    pub ln2_b: Tensor<B, 1>,
}

/// RoBERTa encoder (embeddings + all layers), burn tensors included.
pub struct RobertaEncoder<B: Backend> {
    pub cfg: RobertaConfig,
    pub device: B::Device,
    pub word_emb: Tensor<B, 2>, // (V, E)
    pub tok_type_emb: Tensor<B, 2>,
    pub pos_emb: Tensor<B, 2>,
    pub emb_ln_g: Tensor<B, 1>,
    pub emb_ln_b: Tensor<B, 1>,
    pub layers: Vec<EncoderLayer<B>>,
    /// `1 / sqrt(dims_per_head)`, folded in at load time like torch's
    /// `q @ k.T / sqrt(d)`.
    pub attn_scale: f64,
}

impl<B: Backend> RobertaEncoder<B> {
    /// Build from the state dict of a curated `CuratedTransformer(RobertaEncoder)`
    /// (`curated_encoder.` prefix, e.g.
    /// `curated_encoder.layers.3.mha.input.weight`). Consumes exactly the
    /// encoder tensors; unknown leftovers are an error.
    pub fn from_state_dict(
        cfg: RobertaConfig,
        weights: Vec<crate::torchzip::TorchTensor>,
        device: &B::Device,
    ) -> Result<Self, crate::Error> {
        if cfg.embedding_width != cfg.hidden_width {
            return Err(crate::Error::Unsupported(
                "embedding projection (embedding_width != hidden_width) is not supported; \
                 roberta/xlmr trf models have equal widths"
                    .into(),
            ));
        }
        // The wheel state dict carries the `CuratedTransformer` wrapper
        // prefix ("curated_encoder."); bare-encoder dicts (tests) don't.
        let prefix = if weights.iter().any(|t| t.name.starts_with("curated_encoder.")) {
            "curated_encoder."
        } else {
            ""
        };
        let mut bag = WeightBag::new(weights);
        let p = |n: &str| format!("{prefix}{n}");

        // Embedding paths: RoBERTa wheels wrap the embedding submodules in
        // an extra `inner.` (`embeddings.inner.word_embeddings.weight`);
        // BERT wheels don't (`embeddings.word_embeddings.weight`).
        let emb_key = |bag: &WeightBag, leaf: &str| -> Result<String, crate::Error> {
            let inner = format!("embeddings.inner.{leaf}");
            let plain = format!("embeddings.{leaf}");
            for candidate in [&inner, &plain] {
                if bag.tensors.iter().any(|t| t.name == p(candidate)) {
                    return Ok(p(candidate));
                }
            }
            Err(crate::Error::BadModel(format!(
                "state dict missing embeddings.{leaf} (with or without `inner.`)"
            )))
        };
        let word_emb = weight_to_tensor(bag.take(&emb_key(&bag, "word_embeddings.weight")?)?, device);
        let tok_type_emb = weight_to_tensor(
            bag.take(&emb_key(&bag, "token_type_embeddings.weight")?)?,
            device,
        );
        let pos_emb = weight_to_tensor(bag.take(&emb_key(&bag, "position_embeddings.weight")?)?, device);
        let emb_ln_g = weight_to_vector(bag.take(&emb_key(&bag, "layer_norm.weight")?)?, device);
        let emb_ln_b = weight_to_vector(bag.take(&emb_key(&bag, "layer_norm.bias")?)?, device);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = |n: &str| format!("{prefix}layers.{i}.{n}");
            layers.push(EncoderLayer {
                qkv_w: transposed(bag.take(&p("mha.input.weight"))?, device),
                qkv_b: row(bag.take(&p("mha.input.bias"))?, device),
                attn_out_w: transposed(bag.take(&p("mha.output.weight"))?, device),
                attn_out_b: row(bag.take(&p("mha.output.bias"))?, device),
                ln1_g: weight_to_vector(bag.take(&p("attn_output_layernorm.weight"))?, device),
                ln1_b: weight_to_vector(bag.take(&p("attn_output_layernorm.bias"))?, device),
                ffn_in_w: transposed(bag.take(&p("ffn.intermediate.weight"))?, device),
                ffn_in_b: row(bag.take(&p("ffn.intermediate.bias"))?, device),
                ffn_out_w: transposed(bag.take(&p("ffn.output.weight"))?, device),
                ffn_out_b: row(bag.take(&p("ffn.output.bias"))?, device),
                ln2_g: weight_to_vector(bag.take(&p("ffn_output_layernorm.weight"))?, device),
                ln2_b: weight_to_vector(bag.take(&p("ffn_output_layernorm.bias"))?, device),
            });
        }
        bag.expect_empty()?;

        let dims_per_head = (cfg.hidden_width / cfg.num_attention_heads) as f64;
        Ok(RobertaEncoder {
            cfg,
            device: device.clone(),
            word_emb,
            tok_type_emb,
            pos_emb,
            emb_ln_g,
            emb_ln_b,
            layers,
            attn_scale: 1.0 / dims_per_head.sqrt(),
        })
    }

    pub fn config(&self) -> &RobertaConfig {
        &self.cfg
    }

    pub fn device(&self) -> &B::Device {
        &self.device
    }

    /// Forward a padded piece-id batch `(batch, seq)`; pads must be filled
    /// with `padding_idx`. Returns the last hidden layer `(batch, seq, hidden)`
    /// (what `PyTorchTransformerOutput.layer_hidden_states[-1]` holds after
    /// the wrapper strips padding).
    pub fn forward(&self, input_ids: &Tensor<B, 2, Int>) -> Tensor<B, 3> {
        self.forward_traced(input_ids)
            .pop()
            .expect("at least the embedding output")
    }

    /// Forward returning `[embedding_output, after_layer_0, .., after_layer_N]`
    /// (mirrors `PyTorchTransformerOutput.all_outputs`). Debug/parity aid.
    pub fn forward_traced(&self, input_ids: &Tensor<B, 2, Int>) -> Vec<Tensor<B, 3>> {
        let _ = &self.device;
        let dims = input_ids.shape().dims;
        let (b, s) = (dims[0], dims[1]);
        let h = self.cfg.hidden_width;
        let heads = self.cfg.num_attention_heads;
        let dh = h / heads;
        let pad = self.cfg.padding_idx;

        // AttentionMask(x.ne(padding_idx)) -> additive logit mask
        // (`(1.0 - bool_mask.int()) * -3.4028234663852886e38`).
        let mask_bool = input_ids.clone().not_equal_elem(pad);
        let logit_mask = (1.0f32 - mask_bool.clone().float()) * -3.4028234663852886e38; // (B,S)

        let positions: Tensor<B, 2, Int> = match self.cfg.position_style {
            PositionStyle::CumsumPadOffset => {
                // RobertaEmbeddings._get_position_ids: cumsum(non-pad) * mask + pad.
                let run_lengths = mask_bool.int(); // 1 for real tokens, 0 for pad
                let cumulative = float_cumsum(run_lengths.clone().float(), 1); // 1..k over non-pads
                (cumulative * run_lengths.float() + pad as f32).int()
            }
            PositionStyle::Arange => {
                // BertEmbeddings._get_position_ids: arange(seq_len) per row.
                let mut row = vec![0i64; s];
                for (i, r) in row.iter_mut().enumerate() {
                    *r = i as i64;
                }
                Tensor::from_data(
                    burn::tensor::TensorData::new(row, [1, s]),
                    &self.device,
                )
                .repeat_dim(0, b)
            }
        };

        // BertEmbeddings.forward: word + token_type(0) + position -> LayerNorm
        // select(0, ids) is the embedding-row lookup: (N,) -> (N, h).
        let flat_ids = input_ids.clone().reshape([b * s]);
        let word = self.word_emb.clone().select(0, flat_ids).reshape([b, s, h]);
        let flat_pos = positions.reshape([b * s]);
        let pos = self.pos_emb.clone().select(0, flat_pos).reshape([b, s, h]);
        // token_type ids are all zeros -> row 0 broadcast over (B,S)
        // (BERT wheels carry type_vocab_size=2, so slice the row out).
        let tok_type = self
            .tok_type_emb
            .clone()
            .slice([0..1usize, 0..h])
            .reshape([1, 1, h]);
        let mut x = word + tok_type + pos;
        x = layernorm(x, &self.emb_ln_g, &self.emb_ln_b, self.cfg.layer_norm_eps);
        let mut traced = vec![x.clone()];

        for layer in &self.layers {
            // fused qkv: (B,S,3h)
            let qkv = affine3(x.clone(), &layer.qkv_w, &layer.qkv_b);
            let q = qkv.clone().slice([0..b, 0..s, 0..h]);
            let k = qkv.clone().slice([0..b, 0..s, h..2 * h]);
            let v = qkv.slice([0..b, 0..s, 2 * h..3 * h]);

            // split heads: (B, H, S, dh)
            let split = |t: Tensor<B, 3>| t.reshape([b, s, heads, dh]).swap_dims(1, 2);
            let q = split(q);
            let k = split(k);
            let v = split(v);

            // ScaledDotProductAttention
            let scores = q.matmul(k.swap_dims(2, 3)) * self.attn_scale as f32; // (B,H,S,S)
            let scores = scores + logit_mask.clone().reshape([b, 1, 1, s]);
            let attn = softmax(scores, 3);
            let ctx = attn.matmul(v).swap_dims(1, 2).reshape([b, s, h]); // combine heads
            let attn_out = affine3(ctx, &layer.attn_out_w, &layer.attn_out_b);
            x = layernorm(x + attn_out, &layer.ln1_g, &layer.ln1_b, self.cfg.layer_norm_eps);

            let ffn = affine3(x.clone(), &layer.ffn_in_w, &layer.ffn_in_b);
            let ffn = match self.cfg.hidden_act {
                // exact erf GELU (torch.nn.GELU default): x * Phi(x)
                Activation::Gelu => {
                    let half = ffn.clone() * 0.5;
                    let cdf = (ffn.clone() * (1.0 / std::f64::consts::SQRT_2 as f32)).erf() + 1.0;
                    half * cdf
                }
                Activation::GeluNew => {
                    let c = 0.7978845608028654f32; // sqrt(2/pi)
                    let inner = (ffn.clone() + ffn.clone().powf_scalar(3.0) * 0.044715) * c;
                    ffn * 0.5 * (1.0 + inner.tanh())
                }
                Activation::Relu => burn::tensor::activation::relu(ffn),
            };
            let ffn_out = affine3(ffn, &layer.ffn_out_w, &layer.ffn_out_b);
            x = layernorm(x + ffn_out, &layer.ln2_g, &layer.ln2_b, self.cfg.layer_norm_eps);
            traced.push(x.clone());
        }
        traced
    }

    /// Forward for a single unpadded sequence, returning `(seq, hidden)`.
    pub fn forward_seq(&self, piece_ids: &[i64]) -> Tensor<B, 2> {
        let device = self.device.clone();
        let ids = Tensor::<B, 2, Int>::from_data(
            burn::tensor::TensorData::new(piece_ids.to_vec(), [1, piece_ids.len()]),
            &device,
        );
        self.forward(&ids).squeeze::<2>(0)
    }
}

fn weight_to_vector<B: Backend>(t: crate::torchzip::TorchTensor, device: &B::Device) -> Tensor<B, 1> {
    let n = t.data.len();
    Tensor::<B, 1>::from_data(burn::tensor::TensorData::new(t.data, [n]), device)
}

fn row<B: Backend>(t: crate::torchzip::TorchTensor, device: &B::Device) -> Tensor<B, 2> {
    let n = t.data.len();
    Tensor::<B, 2>::from_data(burn::tensor::TensorData::new(t.data, [1, n]), device)
}

/// `x (N, in) @ w (in, out) + b (1, out)` on the flattened leading dims.
pub fn affine3<B: Backend>(x: Tensor<B, 3>, w: &Tensor<B, 2>, b: &Tensor<B, 2>) -> Tensor<B, 3> {
    let dims = x.shape().dims;
    let (d0, d1) = (dims[0], dims[1]);
    let out = w.shape().dims[1];
    let flat = x.reshape([d0 * d1, w.shape().dims[0]]);
    let y = flat.matmul(w.clone()) + b.clone();
    y.reshape([d0, d1, out])
}

/// torch.nn.LayerNorm(last dim, eps): biased variance, mean-centered.
pub fn layernorm<B: Backend>(x: Tensor<B, 3>, g: &Tensor<B, 1>, b: &Tensor<B, 1>, eps: f64) -> Tensor<B, 3> {
    let (var, mean) = x.clone().var_mean_bias(2);
    // torch.nn.LayerNorm: (x - mean) / sqrt(var + eps) * weight + bias
    let normed = (x - mean) * (var + eps as f32).sqrt().recip();
    normed * g.clone().reshape([1, 1, g.shape().dims[0]])
        + b.clone().reshape([1, 1, b.shape().dims[0]])
}

/// Inclusive prefix sum along dim 1 for f32 tensors (burn 0.18 has no
/// cumsum op; the values are small non-negative integers so exactness holds).
fn float_cumsum<B: Backend>(x: Tensor<B, 2>, dim: usize) -> Tensor<B, 2> {
    debug_assert_eq!(dim, 1);
    let dims = x.shape().dims;
    let (b, s) = (dims[0], dims[1]);
    let mut out = x.clone().slice([0..b, 0..1]);
    for i in 1..s {
        let prev = out.clone().slice([0..b, (i - 1)..i]);
        let cur = x.clone().slice([0..b, i..(i + 1)]);
        out = Tensor::cat(vec![out, prev + cur], 1);
    }
    out
}

/// The ndarray CPU backend (alias for tests/callers).
pub type NdArrayB = burn::backend::NdArray;

/// Convenience: the concrete ndarray CPU encoder used by tests and the
/// initial parity work.
pub type CpuEncoder = RobertaEncoder<NdArrayB>;

/// The ndarray CPU device.
pub fn cpu_device() -> NdArrayDevice {
    NdArrayDevice::Cpu
}

/// The backend [`TransformerPipe`](crate::pipeline::TransformerPipe) runs on
/// by default: `Wgpu` with the `wgpu` feature — the wgpu runtime
/// auto-selects the best adapter the driver exposes (Metal on macOS) —
/// or CPU ndarray without it. (Burn 0.18 has no `Autodetect` wrapper; the
/// wgpu runtime performs the adapter selection itself.)
#[cfg(feature = "wgpu")]
pub type DefaultBackend = burn::backend::Wgpu;
#[cfg(not(feature = "wgpu"))]
pub type DefaultBackend = burn::backend::NdArray;

/// Device for [`DefaultBackend`].
#[cfg(feature = "wgpu")]
pub type DefaultDevice = burn::backend::wgpu::WgpuDevice;
#[cfg(not(feature = "wgpu"))]
pub type DefaultDevice = burn::backend::ndarray::NdArrayDevice;

/// Device for the default backend. With `wgpu`: the auto-selected adapter
/// (`WgpuDevice::default()`); otherwise CPU.
pub fn default_device() -> DefaultDevice {
    #[cfg(feature = "wgpu")]
    {
        DefaultDevice::default()
    }
    #[cfg(not(feature = "wgpu"))]
    {
        DefaultDevice::Cpu
    }
}
