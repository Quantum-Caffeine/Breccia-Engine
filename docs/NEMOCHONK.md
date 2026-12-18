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

- 1 048 tenseurs : **598 F32**, **394 Q8_0**, **56 MXFP4** (type GGML 39).
- Les 56 tenseurs MXFP4 sont les poids d'experts `ffn_down_exps.weight` et `ffn_up_exps.weight` des **28 couches MoE**
  (couches 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37).
  Répartition par shard : shard 1 = 541 F32 / 359 Q8_0 / 52 MXFP4 (952 tenseurs) ; shard 2 = 57 F32 / 35 Q8_0 /
  4 MXFP4 (96 tenseurs).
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

---

# Conception : trunk et offload des experts (`nemochonk`)

Statut : **document de conception uniquement**. Aucun portage du trunk, du loader de poids ou des kernels n'est
implémenté dans cette branche. Les noms de tenseurs et dimensions ci-dessous sont ceux observés dans les deux
shards ; les formules non encore vérifiées contre une implémentation de référence sont marquées « à confirmer ».

## 1. Contraintes et budget mémoire observés

Le fichier complet pèse 53,36 GB (49,52 GB + 3,86 GB) et ne tient pas dans 32 Go de VRAM. La ventilation mesurée
sur les en-têtes/tables de tenseurs (sans lire les poids) est :

| Catégorie | Tenseurs | Taille |
|---|---:|---:|
| Experts routés `ffn_up_exps` / `ffn_down_exps` (MXFP4, 28 couches) | 56 | **47,916 GB** |
| Attention + indexer (`attn_*`, `indexer.*`) | 288 | 2,331 GB |
| Tête + embeddings (`token_embd`, `output`, `output_norm`, `hc_head_read`) | 4 | 1,711 GB |
| FFN dense, latent MoE et normes (`ffn_*`, `exp_probs_b`) | 264 | 1,387 GB |
| SSM (`ssm_*`) | 192 | 0,019 GB |
| Hyper-connections (`hc_*`) | 244 | < 0,001 GB |
| **Total** | **1 048** | **53,364 GB** |

Détail par couche MoE : `ffn_up_exps` [768, 4096, 512] MXFP4 = 1 671 168 octets par expert ;
`ffn_down_exps` [4096, 768, 512] MXFP4 = 1 671 168 octets par expert ; soit **3 342 336 octets par expert**,
**1,711 GB par couche** (512 experts) et **47,916 GB pour les 28 couches**. Même avec 32 Go de VRAM, il manque
environ 16 Go pour les seuls experts, sans compter le trunk, le KV/SSM et les buffers de prefill : l'offload est
donc une exigence de conception, pas une optimisation optionnelle.

## 2. Conception du trunk

### 2.1 Configuration et métadonnées

Étendre `ModelConfig` (`src/config.rs`) avec un profil `nemochonk` explicite plutôt qu'un alias :

- dimensions globales : `n_layer = 40`, `n_embd = 3072`, `n_vocab = 262144`, `n_head = 16`,
  `head_dim = 256` (`attention.key_length`/`value_length`), `rope_base = 10000.0`, `eps = 1e-5` ;
- tableaux par couche (40 entrées) : `head_count_kv`, `feed_forward_length`, `expert_feed_forward_length` ;
  `head_count_kv` vaut 1 sur les couches 3, 7, 12, 17, 22, 27, 32, 36 et 0 ailleurs ;
- champs SSM : `ssm_conv = 4`, `ssm_d_state = 128`, `ssm_n_group = 24`, `ssm_dt_rank = 24`,
  `ssm_d_inner = 1536` ;
- champs HC : `hc_n = 3` ;
- champs indexer : `idx_n_head = 4`, `idx_head_dim = 128`, `idx_top_k = 2048` ;
- champs MoE : `n_expert = 512`, `n_expert_used = 10`, `n_expert_shared = 1`,
  `moe_latent = 768`, `expert_weights_scale = 3.16`, `expert_weights_norm = true`,
  `router_sigmoid = true`, `router_bias_space = Score`, `expert_gating_func = 2` (ReLU² à confirmer) ;
- aucune couche MTP/nextn ni PLE/Engram dans ce fichier.

Le chargeur doit valider la cohérence des tableaux par couche et accepter la couche 36 répartie entre les deux
shards (le shard 1 porte 6 tenseurs de la couche 36, le shard 2 les 24 autres). `Weights::validate` doit accepter
les noms `nemochonk` et refuser les dimensions incohérentes.

### 2.2 Pipeline par couche

Chaque couche combine, selon les tenseurs présents :

1. **Hyper-connections (3 flux)** : `hc_attn_read/mix/write` avant l'attention/SSM, puis
   `hc_ffn_read/mix/write` avant le FFN/MoE ; `hc_moe_read` sur les couches MoE ; `hc_head_read` en sortie.
   Réutiliser le modèle HC existant (`hc_mix`, `hc_read`, `hc_write`) en vérifiant que `hc_n = 3` et les matrices
   `[3,3]` / `[3]` correspondent au même contrat que Qwen4 (`hc_n = 4`).
2. **Mixer** :
   - couches 0–1, 2, 4–6, 8–11, 13–16, 18–21, 23–26, 28–31, 33–35, 38–39 : attention + SSM ;
   - couches 3, 7, 12, 17, 22, 27, 32, 36 : attention + indexer, **sans SSM** ;
   - la présence de `ssm_*` et `indexer.*` est le discriminant observé, cohérent avec `head_count_kv`.
3. **FFN** :
   - couches 0–1 et 38–39 : FFN dense `ffn_up`/`ffn_down` (`n_ff = 12288`) ;
   - couches 2, 6, 11, 16, 21, 26, 31, 35 : aucun tenseur FFN (le mixer SSM/attention porte seul la couche) ;
   - 28 autres couches : MoE latent (§3).

### 2.3 Attention et indexer

- Couches avec `head_count_kv = 1` : `attn_q` [3072, 4096], `attn_k` [3072, 256], `attn_v` [3072, 256],
  `attn_output` [4096, 3072] ; `attn_norm` [3072] ; pas de `attn_gate`.
- Couches sans KV : `attn_q` [3072, 3072], `attn_k` [3072, 9216], `attn_v` [3072, 4608],
  `attn_gate` [3072, 1536], `attn_output` [1536, 3072]. La sémantique exacte de ces projections (compression /
  état récurrent / gate) doit être confirmée contre la référence amont avant implémentation.
- Indexer (couches 3, 7, 12, 17, 22, 27, 32, 36) : `indexer.attn_q_b` [3072, 512] Q8_0,
  `indexer.attn_k` [3072, 128] Q8_0, `indexer.proj` [3072, 4] F32, `indexer.q_norm.weight/bias` [3072],
  `indexer.k_norm.weight/bias` [128]. La sélection sparse (`top_k = 2048`) et le pooling doivent être définis
  explicitement ; ne pas réutiliser tel quel le QSA de Qwen4 sans vérifier les dimensions et l'ordre des têtes.

### 2.4 SSM

Tenseurs par couche SSM : `ssm_a` [24] F32, `ssm_alpha` [3072, 24] Q8_0, `ssm_beta` [3072, 72] Q8_0,
`ssm_conv1d` [4, 16896] F32, `ssm_dt.bias` [24] F32, `ssm_norm` [1536] F32. La forme `16896` (conv kernel 4)
et les dimensions `inner_size = 1536`, `state_size = 128`, `group_count = 24`, `time_step_rank = 24` diffèrent
du DeltaNet Qwen4 actuel : prévoir une variante `Ssm` dédiée dans `LayerKind` et des kernels/CPU de référence
propres, plutôt qu'un mapping forcé sur `deltanet`.

## 3. MoE latent : routage et calcul

Pour chaque couche MoE, les tenseurs observés sont :

- `ffn_pre_exp_norm` [3072], `ffn_norm` [3072], `ffn_routed_norm` [768] ;
- `ffn_gate_inp` [3072, 512] F32 (routeur), `exp_probs_b.bias` [512] F32 ;
- `ffn_latent_down` [3072, 768] Q8_0, `ffn_latent_up` [768, 3072] Q8_0 ;
- `ffn_up_exps` [768, 4096, 512] MXFP4, `ffn_down_exps` [4096, 768, 512] MXFP4 ;
- `ffn_up_shexp` [3072, 4096] Q8_0, `ffn_down_shexp` [4096, 3072] Q8_0 (expert partagé).

Pipeline proposé (à confirmer sur la référence) :

1. Normaliser l'entrée avec `ffn_pre_exp_norm` puis projeter vers le latent 768 via `ffn_latent_down`.
2. Router sur l'état 3072 : logits `x @ ffn_gate_inp`. `router_bias_space = score` et `expert_gating_func = 2` :
   appliquer l'activation sigmoïde puis le biais `exp_probs_b.bias` dans l'espace des scores (et non dans les
   logits), sélectionner les top-10 experts ; normaliser les poids (`expert_weights_norm = true`) puis multiplier
   par `expert_weights_scale = 3.16`. L'ordre exact biais/activation/normalisation doit être validé.
3. Pour chaque expert routé : `h = relu(up_e(x_latent))²`, puis `down_e(h)` ; sommer pondéré dans le latent 768.
   Aucun tenseur `ffn_gate_exps` n'existe : l'activation ReLU² s'applique donc à l'unique projection montante
   (`ffn_up_exps`), à confirmer contre la référence.
4. Expert partagé : appliquer `ffn_up_shexp` / ReLU² / `ffn_down_shexp` sur l'entrée 3072 et ajouter au résultat.
5. Normer le latent routé (`ffn_routed_norm`), remonter 768 → 3072 via `ffn_latent_up`, puis combiner avec
   l'expert partagé et la connexion résiduelle/HC (`hc_moe_read`).

Le premier portage doit implémenter ce bloc en référence CPU pure et le tester sur un petit GGUF synthétique
(quelques couches, 2–4 experts, MXFP4) avant toute accélération.

## 4. Offload et streaming des experts

### 4.1 Trois niveaux de résidence

1. **VRAM (cache résident)** : slots d'experts chauds sur chaque GPU, gérés par `ExpertCache`
   (`src/expert_cache.rs`) ; budget = VRAM libre − marge `--vram-margin` − poids denses/trunk − KV/état SSM −
   scratch prefill. Pour un modèle de 95B, viser les experts les plus utilisés par le profil de routage.
2. **RAM hôte épinglée** : experts non résidents copiés une fois depuis le GGUF mappé dans un pool hôte épinglé
   (`Backend::alloc_shared_host`, mémoire portable/mapped, `host_share`, `CpuWorker`). Le CPU exécute les experts
   manquants pendant que le GPU traite les experts résidents et le trunk ; les résultats sont combinés via le
   mailbox existant (`src/cpu_worker.rs`).
3. **SSD / fichier mappé** : experts froids lus à la demande depuis les shards GGUF (`memmap2`, `weights::Prefetch`,
   `Pages::Cold`/`Drop`). Un prefetch asynchrone par couche suivante peut être déclenché à partir du routage du
   token/chunk précédent (`GpuModel::prefetch_next`, `STRATA_MOE_PREFETCH`). Cette couche est optionnelle : si le
   pool hôte épinglé couvre tous les experts non résidents, le SSD n'est lu qu'au premier chargement.

Budget indicatif (à calculer à l'exécution, jamais codé en dur) :

```text
experts_total        = 47.916 GB (28 couches × 512 experts × 3,342,336 octets)
resident_vram_bytes  = free_vram - margin - dense_trunk - kv_state - prefill_scratch
host_pinned_bytes    = min(host_budget, experts_total - resident_vram_bytes)
ssd_backed_bytes     = experts_total - resident_vram_bytes - host_pinned_bytes
```

Les valeurs inconnues (VRAM libre réelle, budget hôte, taux de succès du cache, bande passante SSD/PCIe) doivent
rester explicites dans les logs et l'UI ; ne pas afficher un budget « estimé » comme mesuré.

### 4.2 Transfert une fois par chunk

- **Prefill** : pour chaque chunk de `C` tokens et chaque couche MoE, calculer le routage de toutes les lignes,
  construire les paires `(expert, ligne)` groupées par expert, puis copier chaque expert manquant
  (`ffn_up_exps` + `ffn_down_exps`, 3,34 Mo par expert) **une seule fois par couche et par chunk** dans un slot
  de staging, pas une fois par token. Exécuter ensuite le GEMM groupé / le chemin CPU sur toutes les lignes de
  l'expert. Réutiliser le pipeline de staging de `src/gpu_model/prefill.rs` (`STAGE_GROUPS`, `STAGE`, staging par
  groupe, recouvrement copie/calcul) en le paramétrant par la taille de slot NemoChonk (2 matrices, MXFP4).
- **Decode** : top-10 experts par token et par couche ; préfétcher la couche suivante à partir du routage courant
  (`pids`/`prefetch_next`) et laisser `CpuWorker` traiter les experts non résidents. Un slot résident ne doit pas
  être rechargé ; un expert non résident est copié une fois puis réutilisé tant qu'il reste dans le pool.
- **Cache** : conserver `ExpertCache::adapt` (échanges froid/chaud), `save_profile`/`profile_update` (profil de
  routage par modèle, 28 × 512 compteurs) et `fit_below`/`resize` (arbitrage entre cache d'experts et slab de
  prefill). Adapter `MATS` (actuellement 3 matrices `ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`) à une
  description par modèle `ExpertLayout { mats: [ffn_up_exps, ffn_down_exps], ... }`, avec des slots de
  3 342 336 octets alignés.

### 4.3 Choix de quantification et kernels

- `src/quant/mod.rs` déquantifie déjà MXFP4 (`unpack_mxfp4`, bloc de 32 éléments, 17 octets) et
  `src/cpu_moe.rs` route MXFP4 vers les noyaux CPU génériques (`affine_layouts!`).
- `GgmlType::gpu` retourne actuellement `false` pour `MXFP4` : le premier jalon doit exécuter les experts routés
  sur CPU/hôte (ce qui est de toute façon nécessaire pour l'offload), et garder le trunk dense Q8_0/F32 sur GPU.
- Des kernels GPU MXFP4 (CUDA/HIP/Vulkan) pourront être ajoutés plus tard pour les experts résidents ; ils ne
  doivent pas être un prérequis au premier jalon de parité CPU.

## 5. Réutilisation de l'infrastructure existante

| Besoin NemoChonk | Infrastructure à réutiliser | Adaptation nécessaire |
|---|---|---|
| Pools d'experts VRAM, table expert→slot, adaptation | `src/expert_cache.rs` (`ExpertCache`, `Pool`, `LayerExperts`, `fit_below`, `resize`, `adapt`, `save_profile`) | `MATS` paramétrable (2 matrices, tailles différentes), slot 3,34 Mo, profil 28×512 |
| Calcul CPU des experts manquants, mailbox | `src/cpu_worker.rs` (`CpuWorker`, `Mailbox`), `src/cpu_moe.rs` (`int_dot*`, `experts_fused`) | vérifier les kernels MXFP4 pour les formes 768→4096→768, top-10 + partagé, ReLU² |
| Staging prefill et recouvrement copies/GEMM | `src/gpu_model/prefill.rs` (`STAGE_GROUPS`, `STAGE`, `Scratch`, staging par groupe) | taille de slot 2 matrices MXFP4, buffers latent 768, routage groupé par chunk |
| Offload hôte/SSD et prefetch | `src/weights.rs` (`Prefetch`, `fits_ram`, `drop_cached`, `cold`), `memmap2` | lecture des experts MXFP4 mappés, prefetch par couche |
| Trunk GPU, HC, attention, SSM | `src/gpu_model.rs` (`Layer`, `GpuModel`, `hc_*`), `src/backend.rs` | nouvelle variante de couche `NemoChonk` ; HC 3 flux ; SSM/indexer dédiés |
| Métadonnées/quant | `src/gguf.rs`, `src/quant/mod.rs` | validation `nemochonk.*`, tableaux par couche, MXFP4 déjà présent |
| Calibration/UI | `calibrate.rs`, `ui.rs` | exposer le profil, la résidence experts et le budget VRAM |

## 6. Risques et points à confirmer

- Aucune implémentation de référence `nemochonk` n'est présente dans ce dépôt ni dans upstream `main` (`ca1ec6f`) :
  les formules exactes d'attention/indexer, de SSM, de routage (ordre biais/sigmoïde/normalisation) et de ReLU²
  doivent être vérifiées avant de figer le code.
- `head_count_kv = 0` sur 32 couches alors que des tenseurs `attn_*` existent : la sémantique de ces couches doit
  être comprise (mixer hybride) avant d'écrire le forward.
- Les experts sont en MXFP4, non supporté par les kernels GPU actuels ; le premier jalon doit assumer un chemin
  CPU/hôte explicite.
- La couche 36 est coupée entre deux shards : le chargeur doit gérer les plages de tenseurs inter-shards.
- Les performances dépendront fortement du ratio VRAM/RAM/SSD, de la PCIe et du taux de réutilisation des experts ;
  aucune mesure de débit n'est revendiquée pour `nemochonk`.

## 7. Plan de portage proposé (jalons validables)

1. **J1 — métadonnées et validation** : `nemochonk` dans `ModelConfig`, tableaux par couche, validation des
   tenseurs, inspection `info` sans forward. Test synthétique minimal.
2. **J2 — référence CPU** : tokenizer `tekken-num3` (déjà fait), embedding, HC 3 flux, attention/indexer, SSM,
   FFN dense, MoE latent MXFP4 en CPU pur, avec un petit GGUF synthétique et comparaison à une référence
   numérique.
3. **J3 — offload CPU/hôte** : intégration `ExpertCache`/`CpuWorker` pour experts non résidents, pool hôte épinglé,
   transfert une fois par chunk en prefill, tests de parité CPU/GPU sur petit modèle puis sur le modèle réel si
   la mémoire le permet.
4. **J4 — trunk GPU et cache résident** : couches denses/attention/SSM/HC sur GPU, experts résidents dans les
   slots VRAM, métriques de résidence et budget VRAM dans les logs et l'UI.
5. **J5 — SSD/prefetch et kernels MXFP4 GPU** : prefetch asynchrone depuis les shards mappés, puis kernels
   MXFP4 CUDA/HIP/Vulkan si le profiling montre un gain ; validation de parité et de débit.

Aucun de ces jalons n'est commencé dans la présente tâche.
