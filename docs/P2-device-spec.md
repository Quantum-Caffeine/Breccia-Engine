# P2 — `DeviceSpec` et fondation backend-générique

Statut : implémenté localement dans le dépôt `Quantum-Caffeine/Breccia-Engine` (fork officiel de
`dandezign/RustingStrata`). Cette phase ne porte aucun kernel d'optimisation, n'implémente pas le split HIP ni le
transport par mémoire hôte (P3), et ne modifie pas P4–P7. Aucune mesure matérielle mixte n'a été faite : un seul GPU
NVIDIA est présent sur l'hôte de développement et le runtime HIP n'y est pas installé.

## Modèle de données

`src/backend.rs` expose :

```rust
pub enum BackendKind { Cuda, Vulkan, Hip }

pub struct DeviceSpec {
    pub index: usize,
    pub backend: Option<BackendKind>,
}
```

- `DeviceSpec::parse` accepte `INDEX` ou `INDEX:BACKEND` ; `BackendKind` est insensible à la casse et aux espaces
  (`cuda`, `vulkan`, `hip`).
- `DeviceSpec::parse_list` lit une liste séparée par des virgules et conserve l'ordre et les doublons (les chemins
  DeepSeek ouvrent par exemple `0,0`).
- `resolve_specs(specs, --backend)` résout chaque entrée : un backend explicite (`0:hip`) l'emporte sur `--backend` ;
  une entrée nue (`0`) hérite de `--backend` ; sans `--backend`, l'entrée reste `None` et garde l'ancien repli
  CUDA-puis-Vulkan de `backend::open`.
- `validate_specs(specs, --backend)` ajoute les limites du runtime actuel : liste vide, `--backend` inconnu, et toute
  liste multi-device contenant HIP sont refusés. `hip::Gpu` ouvre un seul device par processus (`hipSetDevice` est
  par thread) ; le split HIP est le sujet de P3.
- `check_devices(kind, &[usize])` et `open_all(kind, &[usize])` conservent l'ancienne forme d'appel pour les
  appelants qui ne manipulent que des index.

## Syntaxe CLI et précédence

Toutes les commandes qui prennent `--device` (`bench`, `serve`, `chat`, `generate`, `calibrate`, `check`) parsent
maintenant `DeviceSpec`, avec la valeur par défaut `0`. La syntaxe est `INDEX[:BACKEND]`, la liste étant séparée par
des virgules :

```bash
# Mono-GPU, comportement historique inchangé
rustingstrata serve --model M.gguf --gpu --backend cuda --device 0

# HIP seul (un device par processus en P2)
rustingstrata bench --model M.gguf --gpu --backend hip --device 0
rustingstrata bench --model M.gguf --gpu --device 0:hip

# CUDA multi-device, forme nue ou explicite
rustingstrata bench --model M.gguf --gpu --backend cuda --device 0,1
rustingstrata bench --model M.gguf --gpu --device 0:cuda,1:cuda

# Mixte : accepté par le parseur, refusé à la validation tant que P3 n'est pas là
rustingstrata bench --model M.gguf --gpu --device 0:hip,1:cuda
```

Règles de précédence :

1. Un suffixe explicite (`0:hip`) gagne sur `--backend`, entrée par entrée.
2. Une entrée nue (`0`) hérite de `--backend` (`--backend hip` + `0` = HIP sur le device 0).
3. Sans `--backend`, une entrée nue garde le repli historique : CUDA d'abord, puis Vulkan si CUDA ne se charge pas.
4. `--backend` inconnu est refusé même si chaque entrée porte un backend explicite.
5. Une entrée mal formée (`0:rocm`, `0:`, `:hip`, `0,`, index négatif ou non numérique) est refusée au parsing CLI.

`/api/load` accepte `"device": "0:hip,1:cuda"` via `DeviceSpec::parse_list` et revalide la liste avec
`validate_specs` avant de charger le modèle. `STRATA_DS_DEVICES` (DeepSeek/GLM/Gemma 4/Inkling 2 et autres chemins
propres) accepte la même syntaxe par entrée et applique `validate_specs` ; une liste multi-device contenant HIP ou un
`--backend` inconnu laisse alors le chemin DeepSeek sur CPU avec un message.

## Registre de runtimes par device

`RuntimeRegistry::open(default_backend, &[DeviceSpec])` :

1. appelle `validate_specs` avant d'ouvrir le moindre device (donc sans appel pilote en cas de configuration
   invalide) ;
2. ouvre un backend par entrée, dans l'ordre de `--device`, et stocke `DeviceRuntime { spec, backend }` ;
3. expose `len`, `is_empty`, `iter`, `backends` et `into_backends`.

Le chargement GPU principal (`Engine::runner`) ouvre ses devices via `RuntimeRegistry::open` ; les calibrations
(`calibrate_v2`, `calibrate_spec`) valident la liste avec `validate_specs` et résolvent le backend de chaque entrée
avant d'ouvrir un device, `check` résout le backend de son unique device et `/api/load` valide la liste avant de la
transmettre au runtime. Le mode mono-device actuel reste le comportement par défaut (`--device 0`, backend déduit
comme avant).

## Fichiers de calibration

`calibration_path` conserve les noms historiques pour les entrées nues (`strata-M.json`, `strata-M-vulkan.json`,
`strata-M-dev0-1.json`) et ajoute un suffixe `-spec-...` dès qu'une entrée porte un backend explicite, afin que les
mêmes index sur un autre backend ne partagent pas le même fichier :

| `--device` | Backend | Fichier |
|---|---|---|
| `0` | cuda | `strata-M.json` |
| `0:hip` | cuda | `strata-M-spec-0-hip.json` |
| `0:hip,1:cuda` | cuda | `strata-M-spec-0-hip-1-cuda.json` |
| `0:hip,1` | vulkan | `strata-M-vulkan-spec-0-hip-1-default.json` |

## Compatibilité des quantifications et des modèles

P2 ne change ni les noyaux ni la politique de formats. La compatibilité reste celle des backends existants ; la
table `GgmlType::gpu` (`src/quant/mod.rs`) déclare non prises en charge sur GPU les types `F16`, `Q1_0`, `PQ2_0`,
`PTQ1R`, `Q8_1`, `Q8K` et `MXFP4`, et accepte les autres (dont `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ*`, `NVFP4`,
etc.) indépendamment du nom du backend. Cette liste est une capacité déclarée, pas une validation par backend : P2
ne prétend pas que chaque quantification a été exécutée sur CUDA, Vulkan et HIP, et aucun modèle n'est codé en dur
pour Qwen4 ou Q6_K.

## Script de benchmark

`bench/run.sh` valide désormais `--device` selon la même grammaire `INDEX[:BACKEND]` :

- accepte `0`, `0,1`, `0:hip`, `0:cuda,1:cuda` ;
- refuse les entrées vides, les index non numériques et les backends inconnus ;
- refuse toute liste multi-device dont au moins une entrée résolue est HIP (y compris via `--backend hip`), avec un
  message renvoyant au split P3.

## Validation effectuée et limites

- Tests unitaires Rust : `backend::tests` (parsing, rejet, résolution/précédence, limite HIP mono-device, registre
  validant avant ouverture) et tests CLI (`flag_tests`) pour `bench`, `serve`, `calibrate`, `check`, `/api/load`,
  les marges VRAM et l'aller-retour des arguments de `calibrate` vers `bench`.
- `bench/run.sh` : vérification syntaxique et smoke tests des entrées valides/invalides (voir rapport P2).
- **Non mesuré / non validé** : aucun benchmark CUDA+CUDA, HIP ou mixte n'est possible sur cet hôte (un seul GPU
  NVIDIA, pas de SDK/runtime HIP). Le dual GPU cible — RX 9070 XT (PCIe 4.0 x16 annoncé) + RTX 4060 Ti 16 Go
  (PCIe 3.0 x1 annoncé), puis carte mère bifurquée PCIe 5.0 x8/x8 — reste un objectif matériel non vérifié : la
  négociation PCIe réelle et la topologie devront être contrôlées à l'installation. Aucun débit mixte ni prefill
  >900 tok/s n'est revendiqué.
- **Hors périmètre P2** : split HIP, transport par mémoire hôte (P3), planificateur automatique (P4), kernels RDNA4
  et Ada (P5/P6), validation finale (P7).
