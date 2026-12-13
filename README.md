# Anima Merger 1.1

A local tool for **Anima** image models (2B, 28 blocks, and 2.9B, 40 blocks): merging, baking and extracting LoRAs, porting fine-tunes between 2B and 2.9B, converting LoRA files, and **analyzing** models and LoRAs with visual HTML reports.

Everything runs on your machine. Source files are only read; results are always written as new files.

🇷🇺 [Русская версия](README_RU.md)

## Quick start

**Windows**
1. Unpack the folder anywhere (preferably a path without non-Latin characters).
2. Run `install.bat`. It creates a `venv` and installs torch (CPU build, ~200 MB), gradio and safetensors. Python 3.10–3.12 is required.
3. Optional, recommended for NVIDIA cards: run `install_cuda.bat` to switch to the GPU build of torch. Analysis and LoRA extraction become many times faster.
4. Run `run.bat`. The UI opens at `http://127.0.0.1:7887`.

**Linux:** `./install.sh`, then `./run.sh`.

Set your models, LoRA and output folders at the top and press **Refresh lists**. Folders are remembered in `settings.json`. The language switch (English / Русский) is at the top right; the app restarts itself to apply it.

## AnimaMerger Desktop 0.1

After normal installation, run `desktop.bat` on Windows or `sh desktop.sh` on Linux. On first launch these scripts install PySide6 Essentials and psutil into the project venv. For manual setup in the activated environment run `python -m pip install -r requirements-desktop.txt`, then `python desktop.py`. Language follows application settings or ANIMA_LANG (ru/en).

1. Select a Library folder, refresh and assign checkpoints to A, B and C. LoRAs are listed for reference only.
2. Choose a merge mode, output dtype and a new filename. Enter one M or space-separated values such as `0.25 0.5 0.75`. Grid outputs get an M suffix.
3. Estimate resources, run preflight or enqueue the merge. Each action is a separate job. Check the preflight result before submitting the merge.
4. Select a Queue row to read logs, change priority, cancel or resume held jobs after restart. Finish or cancel work before closing.

Desktop uses the same CLI and scheduler as Gradio. Local history and paths are stored separately in `desktop_queue.json`. Avoid simultaneous heavy jobs or identical output names across clients. The sidebar shows system CPU, RAM and free output disk space. Use Gradio or CLI for Auto M, LoRA operations, Cross and HTML reports.

## What it does

| Tab | What for |
|---|---|
| **Merge / rebase** | `A + (B − C) × M` for models of the same architecture. Modes: `add`, `topk` (only the strongest changes), `dare`, `ortho` (without the part parallel to A's weights), `ortho_delta` (without what A already took from C: no double dose when B and A share a parent; `--proj` sets how much to remove), `normdir`. Several M values at once → one file per value. |
| **Bake LoRA** | Bake one or more LoRA / LoHa / LoKr / DoRA into a model. kohya, diffusion-pipe and ComfyUI formats. Per-block / per-layer multipliers, a limiter against over-baking, a strength grid. A 2B LoRA on a 2.9B model is mapped automatically. |
| **Extract LoRA** | A LoRA from the difference of two models (SVD) with an accuracy estimate. |
| **Mix LoRAs** | Mix several LoRAs into one file without a model: `concat` (exact, rank = sum of ranks) or `svd` (compressed to a chosen rank, accuracy shown). Per-block rules, e.g. composition from one LoRA and line/texture from another. |
| **LoRA converter 2B ↔ 2.9B** | Re-lays LoRA files onto the other architecture by the official expansion layout. The result is a normal LoRA usable in any UI. Batch: a whole folder at once, subfolders included (with an output folder, the subfolder layout is kept; earlier results next to their sources are skipped). |
| **Analysis** | Read-only analyzers with HTML reports (below). |
| **Recipe** | A chain of steps in text (`Flat = merge ...`, then `Final = bake model=$Flat ...`), optional cleanup of intermediate files. Models are looked up by name in the models folder, its subfolders and the output folder (LoRAs in the LoRA folder and its subfolders); if a name occurs twice, give the subfolder: `sub/Model`. |
| **Port 2B ↔ 2.9B** | Port a fine-tune's delta to the other architecture with a block map (`official` layout, computed from the weights, or a saved map). |
| **Block map** | Build and save a 2B ↔ 2.9B block map; `compare` checks the computed map against the layout. |
| **Model info** | Structure of a checkpoint: prefix, blocks, layer names. |

### Analysis

| Analyzer | Answers |
|---|---|
| **Parent** | Which model a fine-tune or merge was made from. Ranking with a confidence verdict, per-block "stripes" for block-wise merges, where the training went. |
| **Family** | A family tree: distance matrix, nearest relatives, bit-identical tensors and fully identical blocks (direct parent / child). |
| **Genome / composition** | Shared "genes" of a family (common style vs. branch splits) and **what each merge is assembled from**, with weights — globally and per block (detects block-weighted merges). |
| **Blocks** | Where models differ from a reference: per block (the 12 inserted 2.9B blocks are marked), per layer type, non-block parts; for 2.9B, whether the original 28 blocks were touched; a file-structure check. |
| **Recipe / metadata** | AnimaMerger steps stored in the file, other mergers' recipes, LoRA training parameters, optional SHA256. Instant: only headers are read. |
| **LoRA analysis** | One LoRA: strength (optionally relative to a model), where it works (blocks, layer types), effective rank, training parameters and **dataset tags** (tags on every image, "junk" tags like signatures and watermarks). Several checkpoints of one training: a curve over steps/epochs that marks where the LoRA "learned" and where only its strength keeps growing (over-baking risk). Step numbers come from file names (`-step500`, `-000010`, `_e10`), metadata, or can be typed in. |

Reports are saved to `reports/` as `.html` (charts; hover for values), `.txt` and `.json`, and are also shown right in the UI. On a GPU they're computed there, otherwise on the CPU.

**Profiles (fast re-analysis).** Parent, Family, Genome and Blocks work from model profiles by default. The first time a model is analyzed it is read once and a small profile (about 7 MB for a 2.9B model) is saved to `profiles/`: the file's fingerprint, its structure, an exact hash of every tensor and a fixed sample of 4096 weights from each tensor. Every later analysis reads only the profiles, so adding one new model to a family of ten means scanning that one model, not all eleven. Distances, shares and merge weights from profiles match the exact run within about 1–2%; identical tensors are found exactly. A renamed or moved file keeps its profile; a changed file gets a new one. For an exact run tick **Exact, no profiles** (CLI: `--exact`). To build profiles in advance (e.g. overnight), open **Analysis → Model profiles** and press **Build profiles for the folder**, or run `python anima_merger.py profile --models <folder>`. The same block shows how many profiles there are and how much space they take, and can clear them.

> LoRA analysis works on the weights. Its under/over-training verdicts are heuristics; images on a fixed seed have the final word.

## Rules per block and layer (`deep`)

As in Forge Neo recipes: `0.5, L16-L27:mlp.layer1 mlp.layer2:0.2, L00-L27:adaln:0`
- a bare number first is the default multiplier;
- `Lx-Ly:patterns:value` — blocks, layer-name substrings separated by spaces, value; the last matching rule wins;
- `adapter:*:0` / `adapter:self_attn:0.5` — rules for the LLM adapter (`llm_adapter`);
- `^cross_attn` — match only from the start of the layer name. Plain `cross_attn` also matches `adaln_modulation_cross_attn`; the tool warns when a rule catches adaLN layers like that.

## Python computation core

Use `merge_core.py` with PyTorch and the adjacent `auto_math.py`. Create one engine per job. Supply matching CPU tensors of equal shape in stable order. Consume the full grid before advancing to the next tensor. Keep the grid width constant for DARE. Treat outputs as read-only because M=0 returns A itself.

`merge_core.recommend_merge` accepts three sources with `get(key)`, `shape(key)` and a `blocks` attribute, three mappings from `("b", block_index, layer_name)` to keys, and a target percentage. Optional `on_step()` runs once per A key. The caller handles key matching, layer rules, file writes and reporting.

```python
import torch
from merge_core import MergeEngine

engine = MergeEngine("ties", density=0.25, seed=42)
a, b, c = torch.ones(4, 4), torch.eye(4), torch.zeros(4, 4)
for tensor in engine.merge(a, b, c, [0.25, 0.5, 1.0]):
    print(tensor.norm().item())
```

## Queue and history

Start operations with the usual Gradio buttons. One worker runs jobs sequentially. A multi-step recipe is one job. Under **Queue and history**, enter an ID, select an action and click **Apply**. The table refreshes every three seconds.

- Waiting jobs have priorities 1, 0 and −1. Lower IDs run first within each priority. Running work is never preempted.
- Cancel by ID for a pending or active job. **Stop** targets only the active job. Completed outputs of earlier steps remain on disk.
- After restart, check the paths and resume each `held` job explicitly. Previously running work becomes `interrupted` and is never automatically repeated. Restored recipes keep intermediate files. Recalculate interactive recommendations after restart.
- Local `task_queue.json` stores commands, paths, the last 100 completed records and error details. Keep it private. Run one app instance per directory. Standalone CLI processes do not use this queue.

## Command line

Every UI action is a command: `python anima_merger.py <command> --help`

`merge`, `bake`, `extract`, `lora-merge`, `lora-convert`, `cross`, `map`, `info`, `parent`, `family`, `genome`, `blocks`, `meta`, `lora-info`, `profile`.

```
python anima_merger.py bake --model MyModel.safetensors --lora style.safetensors:0.7 --out MyModel+style.safetensors
python anima_merger.py lora-convert --lora my_loras_folder --to 40
python anima_merger.py lora-info --loras training_output_folder --model anima_base.safetensors
python anima_merger.py genome --models models_folder --base anima_base.safetensors
```

Set `ANIMA_LANG=en` or `ru` for the language of the CLI messages, `ANIMA_MERGER_PORT` to change the UI port.

## LoRA conflicts and auto balance

On **Bake LoRA**, choose a model, add adapters at their starting strengths and open **LoRA conflicts and auto balance**. Choose a weight change limit (default 2%) and click **Compare and calculate**. Analysis writes no model. **Apply strengths to list** only updates the table. Start baking separately.

- Priorities follow nonempty rows. Leave blank for equal priorities. For example, `3,1` gives the first adapter three times the individual norm allowance of the second when both are active. Use numbers above 0 and up to 100.
- Impact is the adapter delta norm after strength, deep rules and block mapping, divided by the base norm over the union of targeted tensors. Bias and DoRA are included. Combined estimates include the per-layer cap before dtype rounding and grid scaling.
- Pairwise cosine uses shared tensors with nonzero changes before clipping. Negative values indicate opposing directions. A dash means no overlap. Strongest conflict shows the tensor with the most negative dot product. Check visual compatibility with generated samples.
- The squared budget is allocated in proportion to squared priorities. Strengths can only decrease in magnitude and keep their original sign. If the combination still exceeds the limit, all suggestions scale down together. Reduced cancellation may increase the combined delta. Review the before and after estimates. The default 2% is a starting point.
- Recalculate after editing inputs or changing files. Each pair requires comparisons on shared layers, so longer lists use more memory and time.

```bash
python anima_merger.py bake --model Base.safetensors --lora Character.safetensors:0.8 --lora Style.safetensors:0.6 --balance 2 --priorities 3,1
```

The command prints suggestions and an `@@BALANCE` JSON line. Each entry in `pairs` contains two one-based adapter indices, shared tensor count, opposing count, cosine and strongest conflict key.

## Finding a candidate C for B

Select B and open the parent picker in Merge / rebase. Choose candidates or leave the list empty to search models recursively. Compare with B, review the ranking and apply your selection to C. Start the merge separately.

Lower ‖B − C‖ / ‖B‖ means closer weights. Copies of B and incompatible models are excluded. Cached profiles give approximate distances by default. Use exact mode to compare all weights. Choose manually if only one candidate qualifies, the best distance exceeds 20%, or the runner-up is within 30% of the best distance. The closest match may be a later checkpoint.

The command emits JSON prefixed with `@@PARENT`. Add `--exact` for full comparison. Do not combine `--suggest` with `--base`.

```bash
python anima_merger.py parent --target B.safetensors --cands models --suggest
```

## TIES, DARE-TIES and SVD Delta

For `ties` and `dare_ties`, choose A and B sharing a base C. TIES retains the largest absolute entries of each task vector A−C and B−C according to `--density`. DARE-TIES independently drops entries at random and divides survivors by density. Low densities can amplify individual changes substantially.

The sum elects the sign. Only entries matching it are averaged, with zero for ties. M=1 yields C plus this consensus, M=0 keeps A. Intermediate values interpolate linearly. Try M=0.25, 0.5 and 1.

In `svd_delta`, A receives M times a low-rank approximation of B−C capped at `--svd-rank` (default 64). Large matrices use seeded randomized SVD. All grid outputs share one decomposition per matrix. Output size stays comparable at the same dtype. All three modes use plain A + M × (B−C) for scalars and vectors.

```bash
python anima_merger.py merge --a A.safetensors --b B.safetensors --c C.safetensors --mode ties --density 0.2 --m 0.5 --out ties.safetensors
```

## Model and LoRA lineage

Open **Source lineage and training** in the metadata report. Direct inputs come first. The Via column identifies intermediate files for older inputs. Training details refer to the named source. Top-level fields can be inherited from A.

Merger reads existing Anima Trainer `ss_*` fields including the declared base name and SHA-256, epoch, steps, rank and training settings when available. LoRA extraction writes the base filename to `ss_sd_model_name`. A reported base hash is not independently verified. Filenames alone cannot establish ancestry.

The latest recipe stays in `anima_merger`. Merge, cross, bake, extract, lora-convert and lora-merge write a version 1 `anima_lineage` summary. Up to 64 rows are retained, prioritizing direct inputs. Legacy recipes offer partial history only. The summary uses filenames without directories. Original metadata and the current recipe can still include full paths.

```bash
python anima_merger.py meta --files result.safetensors
```

## Resource estimates and Auto M reuse

Click **Estimate RAM and disk** before merging, or append `--estimate` to a merge command with `--out` or `--grid`. This checks output paths and available space including all headers, without writing models or validating weight values. Use `--preflight` separately to check NaN/Inf. Older safetensors versions without get_dtype may need tensor access to identify dtypes.

The RAM figure approximates working tensors from the largest output tensor and mode-specific buffer counts. Mapped files, Python, the OS cache and library workspaces, especially SVD, can raise total usage. Grid variants are processed sequentially per tensor.

In Gradio change the target percentage and click **Calculate M** again. The session keeps the last block measurements without weights. Changing file paths, sizes, modification times, mode, seed or rank cap triggers fresh analysis. Start a new session if replacing files while preserving all these attributes.

## Preflight and M grids

Enter comma-separated values such as `0.2,0.5,0.8` in the Merge tab. **Check without saving** checks output names, combined space per volume, key and shape compatibility, finite matched inputs and finite outputs after casting. The log shows the largest relative block deltas and counts block tensors where the dot product of A−C and B−C is negative. This statistic does not predict image quality. Missing or incompatible tensors keep A's weights.

Preflight runs the calculations without writing model files. It is an optional separate pass. Merge reads the inputs and computes B−C once across the grid. Each result gets independent `{M}` substitutions and a separate seeded DARE generator. Allow disk space for all temporary files. Results are published individually after the full grid finishes computing.

```bash
python anima_merger.py merge --a A.safetensors --b B.safetensors --c C.safetensors --grid 0.2 low.safetensors --grid 0.8 high.safetensors --preflight
```

Remove `--preflight` to write the files. For a single result use `--m 0.5 --out result.safetensors` instead of `--grid`. Single-pass grids are available for `merge`.

## Auto M and adaptive rank

Choose A, B and C, expand **Auto M**, set a target (try 1%) and click **Calculate M**. Preview writes no model. Inspect the skipped keys and table. Uncheck Per block to use a single M. Apply parameters clears deep and the adaLN override, sets non-block M to zero and fills the multipliers. Start the merge separately.

Select the mode first. Auto M supports all modes except nonlinear `normdir` and uses the selected seed. Density and rank use the upper median of estimates from up to 12 sampled block matrices, skipping zero deltas.

- Top-K and TIES target 90% of squared delta energy.
- SVD Delta targets the same energy within the selected rank cap. This may leave the target out of reach.
- DARE and DARE-TIES estimate a keep probability of at least 50%, targeting a relative standard deviation of at most 20% for retained energy on individual samples.
- Both consensus modes sample both task vectors. For CLI merges copy the settings from `@@AUTO`, keeping mode and seed unchanged. For local scaling supply `--block-m` and `--m-nonblock 0`.

Auto M then processes all matching blocks. SVD analysis can cost about as much as a merge. DARE now advances its random stream even for zero multipliers, so older recipes with disabled blocks may produce different results.

For matching tensors in each block, compute the Frobenius norm ratio `r = ‖merge(M=1)−A‖ / ‖A‖`. Global M divides the target fraction by the median nonzero r. Local M divides it by that block's r. Both are capped at one. Zero base or delta norms give a local M of zero. This estimates weight changes. Check visual results on your own prompts.

When extracting a LoRA, leave energy at 0 for fixed ranks or choose e.g. 95% to treat rank and adaLN rank as ceilings. Each layer uses the smallest available rank estimated to retain the requested fraction of squared delta energy before clipping and casting. The log counts layers below target. Your loader must support per-layer ranks.

```bash
python anima_merger.py merge --a A.safetensors --b B.safetensors --c C.safetensors --mode svd_delta --svd-rank 64 --recommend 1
python anima_merger.py extract --tuned B.safetensors --base C.safetensors --energy 0.95 --rank 128 --out style.safetensors
```

Both `merge` and `bake` compute and write one output tensor at a time. Available disk space is checked before writing.

## Partial adapters and output files

Use `--source-blocks 28` or `--source-blocks 40` with `bake`, `lora-convert` or `lora-merge`. The Source LoRA architecture selector applies to the whole list. In a bake recipe use `source_blocks=40`.

Auto reads the `anima_blocks` metadata written by extraction, conversion and adapter mixing. Without metadata, any block 28–39 indicates 2.9B. The complete range 0–27 defaults to 2B. **Explicitly select 2.9B if you trained only blocks 0–27 of a 2.9B model.** Smaller subsets within 0–27 require an explicit choice.

When converting DoRA from 2B to 2.9B, use 0 or 1 for inserted blocks. For fractional strength, bake into the base model.

Choose fresh output names. Existing results will not be overwritten. Recipe steps need unique names. For example, `Final = bake model=Base lora=$Style:0.7` applies a previous step's adapter at strength 0.7.

## Notes

- Saving shows progress and writes `name.safetensors.part` first; an interrupted save never leaves a half-written model under the real name.
- Merging/baking/porting results store how they were made in the file header (`anima_merger` field) — see **Recipe / metadata**.
- Porting between 2B and 2.9B is approximate: after further training, 2.9B blocks are no longer equal to 2B blocks. Always check results on a fixed seed with a grid of M values.

## Dependencies and licenses

[PyTorch](https://pytorch.org) (BSD-3-Clause), [safetensors](https://github.com/huggingface/safetensors) (Apache-2.0), [Gradio](https://gradio.app) (Apache-2.0), [NumPy](https://numpy.org) (BSD-3-Clause). Anima itself is a separate model with its own license; this tool contains no model weights.

## License

AnimaMerger is free software under the [GNU GPL v3](LICENSE): you may use, change and share it, and changed versions you share must stay open under the same license.
