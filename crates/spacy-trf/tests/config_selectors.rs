//! Config constructor values for the SentencePiece-BPE wheels
//! (da_core_news_trf / sl_core_news_trf 3.8.0), VENV-FREE.
//!
//! Ground truth: the wheels' `[components.transformer.model]` sections +
//! shipped state-dict shapes (`curated_encoder.embeddings.inner.*`):
//! da word_embeddings (50005, 768), sl (32005, 768), position_embeddings
//! (514, 768) both, 12 layers. Architecture wiring:
//! `XlmrTransformer.v1` / `CamembertTransformer.v1` — and curated-transformers
//! 0.1.1 builds CamemBERT on `RobertaConfig`/`RobertaEncoder`
//! (`build_camembert_transformer_model_v1` in
//! spacy_curated_transformers.models.architectures), so BOTH wheels use the
//! RoBERTa cumsum-position embedding path with `padding_idx 1`
//! (`RobertaEmbeddings._get_position_ids`) and exact-erf gelu.

use spacy_trf::model::{Activation, PositionStyle, RobertaConfig};

/// da_core_news_trf 3.8.0: XlmrTransformer.v1, vocab_size 50005
/// (50003 SentencePiece-BPE pieces + fairseq special-id headroom).
#[test]
fn xlmr_for_da_matches_da_wheel_config() {
    let cfg = RobertaConfig::xlmr_for_da();
    assert_eq!(cfg.vocab_size, 50005);
    assert_eq!(cfg.embedding_width, 768);
    assert_eq!(cfg.hidden_width, 768);
    assert_eq!(cfg.intermediate_width, 3072);
    assert_eq!(cfg.num_attention_heads, 12);
    assert_eq!(cfg.num_hidden_layers, 12);
    assert_eq!(cfg.max_position_embeddings, 514);
    assert_eq!(cfg.model_max_length, 512);
    assert_eq!(cfg.padding_idx, 1);
    assert_eq!(cfg.type_vocab_size, 1);
    assert_eq!(cfg.layer_norm_eps, 1e-5);
    assert_eq!(cfg.hidden_act, Activation::Gelu);
    assert_eq!(cfg.position_style, PositionStyle::CumsumPadOffset);
    // differs from xlmr_base only in vocab
    let mut base = RobertaConfig::xlmr_base();
    assert_ne!(cfg.vocab_size, base.vocab_size);
    base.vocab_size = 50005;
    assert_eq!(format!("{cfg:?}"), format!("{base:?}"));
}

/// sl_core_news_trf 3.8.0: CamembertTransformer.v1, vocab_size 32005
/// (32000 SentencePiece-BPE pieces + camembert special-id headroom);
/// same encoder class/positions as XLM-R.
#[test]
fn camembert_for_sl_matches_sl_wheel_config() {
    let cfg = RobertaConfig::camembert_for_sl();
    assert_eq!(cfg.vocab_size, 32005);
    assert_eq!(cfg.embedding_width, 768);
    assert_eq!(cfg.hidden_width, 768);
    assert_eq!(cfg.intermediate_width, 3072);
    assert_eq!(cfg.num_attention_heads, 12);
    assert_eq!(cfg.num_hidden_layers, 12);
    assert_eq!(cfg.max_position_embeddings, 514);
    assert_eq!(cfg.model_max_length, 512);
    assert_eq!(cfg.padding_idx, 1);
    assert_eq!(cfg.type_vocab_size, 1);
    assert_eq!(cfg.layer_norm_eps, 1e-5);
    assert_eq!(cfg.hidden_act, Activation::Gelu);
    // the verified fact: curated CamemBERT is a RobertaEncoder, so cumsum
    // positions — NOT the BERT arange path
    assert_eq!(cfg.position_style, PositionStyle::CumsumPadOffset);
}
