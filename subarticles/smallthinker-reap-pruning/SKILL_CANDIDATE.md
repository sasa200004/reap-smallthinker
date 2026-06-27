---
name: smallthinker-reap-pruning
description: Adapt and run Cerebras REAP layerwise expert pruning for Tiiny/SmallThinker-4BA0.6B-Instruct and similar two-input custom-code MoE models. Use when a model has separate router and expert inputs, custom Hugging Face remote code, nonstandard expert/router attribute names, or needs a low-VRAM layerwise pruning workflow with validation before checkpoint saving.
---

# SmallThinker REAP Pruning

## Goal

Run REAP expert pruning for `Tiiny/SmallThinker-4BA0.6B-Instruct` in a low-resource environment while keeping changes isolated, testable, and reusable for future two-input MoE architectures.

Target model:

- Hugging Face repo: `Tiiny/SmallThinker-4BA0.6B-Instruct`
- Architecture: `SmallThinkerForCausalLM`
- `model_type`: `smallthinker`
- Parameters: 4.268B BF16
- Model files storage: about 8.63 GB
- MoE layout: 32 decoder layers, 32 primary experts per layer, top-k 4 active experts
- Expert hidden size: 768
- Hidden size: 1536
- License: Apache-2.0

## Compatibility Verdict

Pruning is feasible, but not with unmodified REAP.

Required REAP-side changes:

1. Register `SmallThinkerForCausalLM` in `MODEL_ATTRS`.
2. Register a `SmallThinkerMoEObserverHookConfig`.
3. Teach the standard observer and layerwise observer to handle MoE modules whose router input and expert input are different positional arguments.
4. Recompute full router logits from `primary_router` because `SmallThinkerMoeBlock.forward()` returns only top-k router logits, not the full `[tokens, num_experts]` logits that REAP metrics require.

Not required:

- No edit to the installed `transformers` package is expected.
- No patch to the remote `modeling_smallthinker.py` is expected for REAP pruning.
- No vLLM integration is needed for pruning if evaluation is disabled.

Recommended execution path:

- Use `python -m reap.layerwise_prune`.
- Set `--do-eval false`.
- Start with a very small observer/prune smoke run before any quality run.
- Avoid standard full-model observer on 6 GB VRAM.

## Why SmallThinker Needs Special Handling

SmallThinker uses:

```python
hidden_states, router_logits = self.block_sparse_moe(router_input, hidden_states)
```

This differs from Qwen/Mixtral-style MoE blocks where one tensor is used for both routing and expert activation measurement.

Inside `SmallThinkerMoeBlock`:

- `primary_router(router_input)` produces full router logits.
- `torch.topk(..., moe_num_active_primary_experts)` selects 4 experts.
- The module returns only the selected top-k logits.
- Experts consume the second input, `hidden_states`.

Therefore REAP must:

- collect expert activations from positional arg 1,
- compute router logits from positional arg 0,
- use `primary_router`, not the module's returned top-k logits.

If this is not done, `selected_experts` is computed over a `[tokens, top_k]` tensor and collapses to indices `0..top_k-1`, corrupting saliency.

## Current Local Patch

Implemented in this working tree:

- `src/reap/model_util.py`
  - Added `SmallThinkerForCausalLM` attribute mapping:
    - MoE block: `block_sparse_moe`
    - router: `primary_router`
    - experts: `experts`
    - expert projections: `up`, `gate`, `down`
    - config expert count: `moe_num_primary_experts`
    - config top-k: `moe_num_active_primary_experts`
- `src/reap/observer.py`
  - Added `router_attr_name`, `expert_input_arg_index`, and `router_input_arg_index` to `MoETransformerObserverConfig`.
  - Added `SmallThinkerMoEObserverHookConfig`.
  - Recomputed full router logits when `router_attr_name` is set.
- `src/reap/layerwise_observer.py`
  - Captures separate expert/router inputs from MoE forward args.
  - Uses the configured router attribute for layerwise metric collection.
- `tests/test_layerwise_observer.py`
  - Added a SmallThinker-like two-input MoE mock.
  - Validates that expert 2 can be selected from full router logits, proving top-k-only returns are not misused.

## Dependency Plan

Keep the project dependency at `transformers==4.55.0` unless a real load test proves otherwise.

Rationale:

- The upstream config reports `transformers_version: 4.53.3`.
- The local project already pins `transformers==4.55.0`.
- The remote code imports APIs present in modern Transformers, including `MoeModelOutputWithPast`, `FlashAttentionKwargs`, `LossKwargs`, and `masking_utils`.
- `trust_remote_code=True` is enough for loading the custom architecture.

Do not modify `transformers` unless one of these failures appears during load:

- Missing imported symbol from `transformers.*`.
- Remote code API mismatch in `modeling_smallthinker.py`.
- `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=True)` fails before weight loading for a version-specific reason.

If a dependency failure appears, first try `transformers==4.53.3` in a disposable environment before editing package source.

## Resource Estimate

Approximate model composition:

- Total params: 4.268B
- Expert params: about 3.624B
- Non-expert params: about 0.644B
- One expert in one layer: 3,538,944 params

Expected BF16 checkpoint sizes:

| Compression ratio | Experts pruned per layer | Experts retained per layer | Approx retained params | Approx BF16 size |
| --- | ---: | ---: | ---: | ---: |
| `0.125` | 4 | 28 | 3.815B | 7.63 GB |
| `0.25` | 8 | 24 | 3.362B | 6.72 GB |
| `0.50` | 16 | 16 | 2.456B | 4.91 GB |

Budget for first real run:

- Model download/cache: about 9 GB
- One pruned checkpoint: 5 to 8 GB depending on compression
- Working artifacts and observer files: usually small compared with checkpoints
- Recommended free disk before full experiment: at least 25 GB
- Recommended CPU RAM: 32 GB or more
- Recommended VRAM for low-resource run: layerwise path with `batch_size=1`

## Experiment Workflow

### Phase 0: Repository Hygiene

1. Confirm the working tree and existing user changes.
2. Keep SmallThinker-specific docs under `subarticles/smallthinker-reap-pruning`.
3. Keep reusable REAP code changes in `src/reap`.
4. Do not run destructive cleanup commands.

### Phase 1: Static Compatibility Check

Verify from Hugging Face metadata:

- `architectures == ["SmallThinkerForCausalLM"]`
- `auto_map` contains `configuration_smallthinker` and `modeling_smallthinker`
- `moe_num_primary_experts == 32`
- `moe_num_active_primary_experts == 4`
- `output_router_logits == false`
- `tokenizer_class == "Qwen2Tokenizer"`

Verify from remote model code:

- decoder layers are under `model.layers`
- MoE module class name is `SmallThinkerMoeBlock`
- MoE module attribute is `block_sparse_moe`
- router attribute is `primary_router`
- experts attribute is `experts`
- expert projections are `up`, `gate`, `down`
- MoE forward receives `(router_input, hidden_states)`
- MoE forward returns top-k router logits, not full router logits

### Phase 2: Unit Tests

Run:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_layerwise_observer.py -q
.venv\Scripts\python.exe -m pytest tests\test_pruning_e2e.py tests\test_layerwise_model_utils.py -q
```

Pass criteria:

- SmallThinker mock test passes.
- Existing Qwen3, Mixtral, DeepSeek, ERNIE, GLM, and Llama4 layerwise utility tests still pass.
- E2E pruning test still prunes experts and router rows consistently.

### Phase 3: Load-Only Smoke

Before downloading all weights on an expensive run, perform a config/tokenizer load:

```powershell
.venv\Scripts\python.exe -c "from transformers import AutoConfig, AutoTokenizer; m='Tiiny/SmallThinker-4BA0.6B-Instruct'; print(AutoConfig.from_pretrained(m, trust_remote_code=True).__class__.__name__); print(AutoTokenizer.from_pretrained(m, trust_remote_code=True).__class__.__name__)"
```

Then perform a full model load only when disk and time are acceptable.

### Phase 4: Observer-Only Smoke

Use the smallest possible calibration:

- `batches_per_category=1`
- `batch_size=1`
- `model_max_length=128`
- `batch_group_size=1`
- `record_pruning_metrics_only=true`
- `run_observer_only=true`
- `do_eval=false`

Pass criteria:

- 32 blocks are detected.
- 32 MoE modules are detected.
- Observer state contains 32 layers.
- First layer total tokens are nonzero.
- Expert frequency shape is `[32]`.
- At least several experts are observed in early smoke; full coverage is not expected with one sample.

### Phase 5: Pruning Smoke

Run one small checkpoint at `compression_ratio=0.25`.

Pass criteria:

- Pruned checkpoint saves.
- `config.moe_num_primary_experts` becomes 24.
- Each layer has 24 experts.
- Each `primary_router.out_features` is 24.
- Tokenizer and custom code files are present in the saved checkpoint, or are copied explicitly if missing.
- A short `generate()` smoke test works with `trust_remote_code=True`.

### Phase 6: Quality Calibration

After smoke succeeds:

- Use `model_max_length=2048`.
- Use `batches_per_category=128` when time allows.
- Keep `batch_size=1`.
- Use `batch_group_size=8`.
- Keep `truncate=false`.
- Keep `renormalize_router_weights=true`.
- Keep `record_pruning_metrics_only=true`.
- Reuse the same observer file for multiple compression ratios.

Recommended compression sweep:

1. `0.125`
2. `0.25`
3. `0.50`

### Phase 7: Evaluation Policy

For this model, do not start with vLLM evaluation.

Reason:

- The architecture is custom-code `smallthinker`.
- vLLM may not recognize it.
- REAP pruning can be validated first with Hugging Face `generate()`.

Use:

- short fixed prompts,
- repeated deterministic greedy decoding,
- optional small lm-eval with HF backend only after generation smoke passes.

## Commands

The companion `experiment_commands.ps1` file contains command templates. Treat them as editable, not final automation.

The prepared quality pruning command is:

```powershell
.\subarticles\smallthinker-reap-pruning\run_quality_pruning.ps1 -CompressionRatio 0.25
```

It fixes:

- `dataset_name=theblackcat102/evol-codealpaca-v1`
- `model_max_length=2048`
- `batches_per_category=128`
- `renormalize_router_weights=true`
- `truncate=false`
- `batch_size=1`
- `batch_group_size=8`
- `record_pruning_metrics_only=true`
- `do_eval=false`

Run observer only first with:

```powershell
.\subarticles\smallthinker-reap-pruning\run_quality_pruning.ps1 -CompressionRatio 0.25 -ObserverOnly
```

## Failure Triage

If no MoE modules are detected:

- Confirm `SmallThinkerMoEObserverHookConfig.module_class_name_to_hook_regex == "SmallThinkerMoeBlock"`.
- Confirm remote code class names did not change.

If all selected experts are only `0..3`:

- Full router logits are not being recomputed.
- Confirm `router_attr_name == "primary_router"`.

If pruning saves but reload fails:

- Inspect saved checkpoint for `configuration_smallthinker.py` and `modeling_smallthinker.py`.
- If missing, copy custom code files from the local HF cache or original repo snapshot.

If output quality collapses:

- Try `0.125` before `0.25`.
- Increase calibration samples.
- Keep `renormalize_router_weights=true`.
- Avoid pruning known outlier/super experts after measuring `max_activations`.

## Skill Conversion Notes

To turn this candidate into an installed skill:

1. Create `~/.codex/skills/smallthinker-reap-pruning/SKILL.md`.
2. Keep the YAML frontmatter and concise workflow sections.
3. Move detailed compatibility notes and estimates into `references/smallthinker.md`.
4. Move PowerShell command templates into `scripts/`.
5. Validate with `quick_validate.py`.
