# Explosion model parity matrix

Rust spacy-rs vs Python spaCy 3.8.21 (vendored build), same 12-text parity batch.

**76 PASS / 88 total / 11 excluded (external tokenizer deps: ja/ko/th/vi/km langs, zh pkuseg)**

| model | version | status | detail |
|---|---|---|---|
| ca_core_news_lg | 3.8.0 | ✅ PASS |  |
| ca_core_news_md | 3.8.0 | ✅ PASS |  |
| ca_core_news_sm | 3.8.0 | ✅ PASS |  |
| ca_core_news_trf | 3.8.0 | ✅ PASS | trf-track batch, ByteBPE (RobertaTransformer.v1): 11/12 texts parity; text [2] errors in Python 3.8.21 itself (same upst |
| da_core_news_lg | 3.8.0 | ✅ PASS |  |
| da_core_news_md | 3.8.0 | ✅ PASS |  |
| da_core_news_sm | 3.8.0 | ✅ PASS |  |
| da_core_news_trf | 3.8.0 | ✅ PASS |  |
| de_core_news_lg | 3.8.0 | ✅ PASS |  |
| de_core_news_md | 3.8.0 | ✅ PASS |  |
| de_core_news_sm | 3.8.0 | ✅ PASS |  |
| de_dep_news_trf | 3.8.0 | ✅ PASS | trf-track batch, WordPiece (BertTransformer.v1, bert-base-german-cased, Arange positions): 11/12 texts parity; text [2]  |
| el_core_news_lg | 3.8.0 | ✅ PASS |  |
| el_core_news_md | 3.8.0 | ✅ PASS |  |
| el_core_news_sm | 3.8.0 | ✅ PASS |  |
| en_core_web_hftrf | 3.8.1 | ⛔ UNSUPPORTED | wheel uses factory 'transformer' (spacy-transformers TransformerModel.v3 + 'hf-pytorch' shim resolving hub name 'roberta |
| en_core_web_lg | 3.8.0 | ✅ PASS |  |
| en_core_web_md | 3.8.0 | ✅ PASS |  |
| en_core_web_sm | 3.8.0 | ✅ PASS |  |
| en_core_web_trf | 3.8.0 | ✅ PASS | trf-track batch (release build): 11/12 texts parity; text [2] errors in Python 3.8.21 itself (blis gemm shape mismatch ( |
| es_core_news_lg | 3.8.0 | ✅ PASS |  |
| es_core_news_md | 3.8.0 | ✅ PASS |  |
| es_core_news_sm | 3.8.0 | ✅ PASS |  |
| es_dep_news_trf | 3.8.0 | ✅ PASS | trf-track batch, WordPiece (BertTransformer.v1, BETO bert-base-spanish-wwm-cased, Arange positions): 11/12 texts parity; |
| fi_core_news_lg | 3.8.0 | ✅ PASS |  |
| fi_core_news_md | 3.8.0 | ✅ PASS |  |
| fi_core_news_sm | 3.8.0 | ✅ PASS |  |
| fr_core_news_lg | 3.8.0 | ✅ PASS |  |
| fr_core_news_md | 3.8.0 | ✅ PASS |  |
| fr_core_news_sm | 3.8.0 | ✅ PASS |  |
| fr_dep_news_trf | 3.8.0 | ✅ PASS | trf-track batch, SentencePiece UNIGRAM (CamembertTransformer.v1, camembert_adapter): 11/12 texts parity; text [2] errors |
| hr_core_news_lg | 3.8.0 | ✅ PASS |  |
| hr_core_news_md | 3.8.0 | ✅ PASS |  |
| hr_core_news_sm | 3.8.0 | ✅ PASS |  |
| it_core_news_lg | 3.8.0 | ✅ PASS |  |
| it_core_news_md | 3.8.0 | ✅ PASS |  |
| it_core_news_sm | 3.8.0 | ✅ PASS |  |
| ja_core_news_lg | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| ja_core_news_md | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| ja_core_news_sm | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| ja_core_news_trf | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| ko_core_news_lg | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| ko_core_news_md | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| ko_core_news_sm | 3.8.0 | ⊘ EXCLUDED | language support excluded (external tokenizer deps) |
| lt_core_news_lg | 3.8.0 | ✅ PASS |  |
| lt_core_news_md | 3.8.0 | ✅ PASS |  |
| lt_core_news_sm | 3.8.0 | ✅ PASS |  |
| mk_core_news_lg | 3.8.0 | ✅ PASS |  |
| mk_core_news_md | 3.8.0 | ✅ PASS |  |
| mk_core_news_sm | 3.8.0 | ✅ PASS |  |
| nb_core_news_lg | 3.8.0 | ✅ PASS |  |
| nb_core_news_md | 3.8.0 | ✅ PASS |  |
| nb_core_news_sm | 3.8.0 | ✅ PASS |  |
| nl_core_news_lg | 3.8.0 | ✅ PASS |  |
| nl_core_news_md | 3.8.0 | ✅ PASS |  |
| nl_core_news_sm | 3.8.0 | ✅ PASS |  |
| pl_core_news_lg | 3.8.0 | ✅ PASS |  |
| pl_core_news_md | 3.8.0 | ✅ PASS |  |
| pl_core_news_sm | 3.8.0 | ✅ PASS |  |
| pt_core_news_lg | 3.8.0 | ✅ PASS |  |
| pt_core_news_md | 3.8.0 | ✅ PASS |  |
| pt_core_news_sm | 3.8.0 | ✅ PASS |  |
| ro_core_news_lg | 3.8.0 | ✅ PASS |  |
| ro_core_news_md | 3.8.0 | ✅ PASS |  |
| ro_core_news_sm | 3.8.0 | ✅ PASS |  |
| ru_core_news_lg | 3.8.0 | ✅ PASS |  |
| ru_core_news_md | 3.8.0 | ✅ PASS |  |
| ru_core_news_sm | 3.8.0 | ✅ PASS |  |
| sl_core_news_lg | 3.8.0 | ✅ PASS |  |
| sl_core_news_md | 3.8.0 | ✅ PASS |  |
| sl_core_news_sm | 3.8.0 | ✅ PASS |  |
| sl_core_news_trf | 3.8.0 | ✅ PASS |  |
| sr_core_news_lg | 3.6.0a5 | ✅ PASS |  |
| sr_core_news_md | 3.6.0a5 | ✅ PASS |  |
| sr_core_news_sm | 3.6.0a5 | ✅ PASS |  |
| sv_core_news_lg | 3.8.0 | ✅ PASS |  |
| sv_core_news_md | 3.8.0 | ✅ PASS |  |
| sv_core_news_sm | 3.8.0 | ✅ PASS |  |
| uk_core_news_lg | 3.8.0 | ✅ PASS |  |
| uk_core_news_md | 3.8.0 | ✅ PASS |  |
| uk_core_news_sm | 3.8.0 | ✅ PASS |  |
| uk_core_news_trf | 3.8.0 | ✅ PASS |  |
| xx_ent_wiki_sm | 3.8.0 | ✅ PASS |  |
| xx_sent_ud_sm | 3.8.0 | ✅ PASS |  |
| zh_core_web_lg | 3.8.0 | ⊘ EXCLUDED | external tokenizer engine: 3.8.0 zh packages ship segmenter='pkuseg' (spacy-pkuseg C extension + bundled weights.npz/fea |
| zh_core_web_md | 3.8.0 | ⊘ EXCLUDED | external tokenizer engine: 3.8.0 zh packages ship segmenter='pkuseg' (spacy-pkuseg C extension + bundled weights.npz/fea |
| zh_core_web_sm | 3.8.0 | ⊘ EXCLUDED | external tokenizer engine: 3.8.0 zh packages ship segmenter='pkuseg' (spacy-pkuseg C extension + bundled weights.npz/fea |
| zh_core_web_trf | 3.8.0 | ⊘ EXCLUDED | 3.8.0 zh packages ship segmenter='pkuseg' (spacy-pkuseg C extension + bundled assets/pkuseg_model); Python word-segments |
