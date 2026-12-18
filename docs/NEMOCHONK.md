# NemoChonk-Nano-95B-A7B (`nemochonk`) — diagnostic

## Statut

- **Pré-tokenizer `tekken-num3` : supporté** dans `src/tokenizer.rs` (regex llama.cpp `LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`,
  `ignore_merges = true`, `add_bos = true` par défaut avant override `tokenizer.ggml.add_bos_token`).
- **Architecture `nemochonk` : NON supportée** par ce dépôt (`ModelConfig::from_gguf` renvoie
  `unsupported architecture 'nemochonk'`). La vérification du coordinateur indique qu'upstream `main` au commit
  `ca1ec6f` ne la supporte pas non plus.
  Le chargement échoue après le tokenizer sur `unsupported architecture 'nemochonk'`.

Le tokenizer ne suffit donc pas à charger le modèle : aucune modification du forward, du loader de poids ni des
backends n'est incluse ici.

## Fichier inspecté (lecture seule, sans chargement des poids)

- Shard 1 : `D:\LLM Models\NemoChonk-Nano-95B-A7B-UD-Q4_K_XL\UD-Q4_K_XL\NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`
  (49 524 185 280 octets, 952 tenseurs, 67 clés GGUF).
- Shard 2 : `...-00002-of-00002.gguf` (3 858 659 584 octets, 96 tenseurs, 3 clés GGUF).
- `split.count = 2`, `split.no = 0/1`, `split.tensors.count = 1048` (total 1 048 tenseurs).
- La couche 36 est répartie entre les deux shards (6 tenseurs d'attention dans le shard 1, le reste dans le shard 2).

## Métadonnées `nemochonk.*` relevées

| Clé | Valeur |
|---|---|
| `general.architecture` | `nemochonk` |
| `general.name` | `NemoChonk-Nano-95B-A7B-Preview` |
| `nemochonk.block_count` | 40 |
| `nemochonk.context_length` | 1 048 576 |
| `nemochonk.embedding_length` | 3072 |
| `nemochonk.vocab_size` | 262144 |
| `nemochonk.feed_forward_length` | tableau de 40 entiers : 12288 pour les couches 0, 1, 38, 39 ; 0 ailleurs |
| `nemochonk.expert_feed_forward_length` | tableau de 40 entiers : 4096 sur les couches MoE ; 0 sur les couches denses/sans FFN |
| `nemochonk.expert_count` | 512 |
| `nemochonk.expert_used_count` | 10 |
| `nemochonk.expert_shared_count` | 1 |
| `nemochonk.expert_weights_scale` | 3.16 |
| `nemochonk.expert_weights_norm` | `true` |
| `nemochonk.expert_gating_func` | 2 |
| `nemochonk.moe_latent_size` | 768 |
| `nemochonk.attention.head_count` | 16 |
| `nemochonk.attention.head_count_kv` | tableau de 40 entiers : 1 sur les couches 3, 7, 12, 17, 22, 27, 32, 36 ; 0 ailleurs |
| `nemochonk.attention.key_length` | 256 |
| `nemochonk.attention.value_length` | 256 |
| `nemochonk.attention.layer_norm_rms_epsilon` | 1e-5 |
| `nemochonk.attention.layer_norm_epsilon` | 1e-6 |
| `nemochonk.attention.indexer.head_count` | 4 |
| `nemochonk.attention.indexer.key_length` | 128 |
| `nemochonk.attention.indexer.top_k` | 2048 |
| `nemochonk.rope.freq_base` | 10000.0 |
| `nemochonk.ssm.conv_kernel` | 4 |
| `nemochonk.ssm.group_count` | 24 |
| `nemochonk.ssm.state_size` | 128 |
| `nemochonk.ssm.time_step_rank` | 24 |
| `nemochonk.ssm.inner_size` | 1536 |
| `nemochonk.hyper_connection.count` | 3 |
| `nemochonk.router_bias_space` | `score` |

Aucune clé `nextn_predict_layers`, `mtp.*` ou `engram.*` n'est présente.

## Tokenizer

| Clé | Valeur |
|---|---|
| `tokenizer.ggml.model` | `gpt2` |
| `tokenizer.ggml.pre` | `tekken-num3` |
| `tokenizer.ggml.add_bos_token` | `True` |
| `tokenizer.ggml.add_eos_token` | `False` |
| `tokenizer.ggml.bos_token_id` | 1 |
| `tokenizer.ggml.eos_token_id` | 2 |
| `tokenizer.ggml.unknown_token_id` | 0 |
| `tokenizer.ggml.padding_token_id` | 11 |
| `tokenizer.ggml.tokens` | 262 144 entrées |
| `tokenizer.ggml.merges` | 532 391 entrées |

`src/tokenizer.rs` accepte maintenant `tekken-num3` avec la regex unique de llama.cpp master
(`LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3`), `ignore_merges = true`, et `add_bos = true` par défaut (le métadata
`tokenizer.ggml.add_bos_token` garde priorité s'il est présent). `clean_spaces = false` correspond au
`ByteLevel::new(false, false, false)` déjà utilisé.

## Tenseurs et structure

- 1 048 tenseurs : **541 F32**, **359 Q8_0**, **52 MXFP4** (type GGML 39).
- Les 52 tenseurs MXFP4 sont les poids d'experts `ffn_down_exps.weight` et `ffn_up_exps.weight` des 26 couches MoE.
- Tête et embeddings : `token_embd.weight` [3072, 262144] Q8_0, `output.weight` [3072, 262144] Q8_0,
  `output_norm.weight` [3072] F32, `hc_head_read.weight` [3, 1, 1, 1] F32.
- Hyper-connections (3 flux) sur toutes les couches : `hc_attn_mix/read/write`, `hc_ffn_mix/read/write`, et
  `hc_moe_read` sur les couches MoE.
- Motifs par couche (0..39) :
  - couches 0–1 et 38–39 : attention + SSM + FFN dense (12288) + HC ;
  - couches 2, 6, 11, 16, 21, 26, 31, 35 : attention + SSM + HC, sans tenseurs FFN ;
  - couches 3, 7, 12, 17, 22, 27, 32, 36 : attention + indexer + MoE latent + HC, sans SSM ;
  - autres couches : attention + SSM + MoE latent + HC.
- Attention : `attn_q`, `attn_k`, `attn_v`, `attn_output`, `attn_gate`, `attn_norm` ; sur les couches avec
  `head_count_kv = 1`, les dimensions sont par exemple `attn_k` [3072, 256], `attn_v` [3072, 256],
  `attn_q` [3072, 4096], `attn_output` [4096, 3072]. Les couches sans KV ont des tenseurs `attn_*` de dimensions
  différentes (par exemple `attn_k` [3072, 9216], `attn_v` [3072, 4608], `attn_gate` [3072, 1536]).
- Indexer (couches 3, 7, 12, 17, 22, 27, 32, 36) : `indexer.attn_k` [3072, 128] Q8_0,
  `indexer.attn_q_b` [3072, 512] Q8_0, `indexer.proj` [3072, 4] F32, `indexer.q_norm.weight/bias` [3072],
  `indexer.k_norm.weight/bias` [128].
- SSM (couches concernées) : `ssm_a` [24] F32, `ssm_alpha` [3072, 24] Q8_0, `ssm_beta` [3072, 72] Q8_0,
  `ssm_conv1d` [4, 16896] F32, `ssm_dt.bias` [24] F32, `ssm_norm` [1536] F32.
- MoE latent : `ffn_gate_inp` [3072, 512] F32, `exp_probs_b.bias` [512] F32,
  `ffn_latent_down` [3072, 768] Q8_0, `ffn_latent_up` [768, 3072] Q8_0,
  `ffn_up_exps` [768, 4096, 512] MXFP4, `ffn_down_exps` [4096, 768, 512] MXFP4,
  `ffn_up_shexp` [3072, 4096] Q8_0, `ffn_down_shexp` [4096, 3072] Q8_0,
  `ffn_pre_exp_norm` [3072], `ffn_routed_norm` [768], `ffn_norm` [3072].
- Aucun tenseur MTP/nextn, Engram/PLE (`per_layer_token_embd.weight`) ou `output.weight` supplémentaire n'a été trouvé.

## Pourquoi ce n'est pas un simple alias

Le modèle combine dans un même bloc :
- attention avec `attn_gate` et indexer sparse (`indexer.*`, `top_k = 2048`) ;
- SSM récurrent (conv kernel 4, state size 128, inner size 1536, group/time-step rank 24) ;
- hyper-connections à 3 flux ;
- MoE à goulot latent (`moe_latent_size = 768`, 512 experts, top-10 + 1 expert partagé, échelle 3.16, gate `score`) ;
- experts quantifiés **MXFP4**, type que `src/quant/mod.rs` sait déquantifier sur CPU mais marque non supporté GPU
  (`GgmlType::gpu` retourne `false` pour `MXFP4`).

`ModelConfig::from_gguf` dans `src/config.rs` ne reconnaît pas `nemochonk` et n'a ni les tableaux par couche
(`feed_forward_length`, `head_count_kv`, `expert_feed_forward_length`), ni les champs SSM/indexer/MoE latent.
`Weights::validate` et le forward `Model`/`GpuModel` n'ont pas ces noms de tenseurs. Un alias vers `qwen4exp` ou
`qwen35moe` produirait des dimensions et des sémantiques fausses.

## Prochaines étapes (hors périmètre de cette tâche)

1. Lire la référence amont de l'architecture `nemochonk` (spécification/implémentation de référence) et confirmer
   la sémantique exacte des tenseurs SSM, attention/indexer, hyper-connections et MoE latent.
2. Ajouter `nemochonk` à `ModelConfig::from_gguf` avec les métadonnées par couche et les validateurs de tenseurs.
3. Implémenter d'abord une référence CPU (`src/model.rs`) : attention + indexer, SSM, HC, MoE latent avec
   déquantification MXFP4, puis tests de parité sur un petit GGUF synthétique.
4. Ajouter les kernels backend (CUDA/HIP/Vulkan) pour MXFP4 et les ops SSM/indexer, ou accepter un fallback CPU
   explicite pour les experts MXFP4.
5. Vérifier le support des shards GGUF (couche 36 répartie entre deux shards) et les tests de génération.
