$ErrorActionPreference = "Stop"

$ModelName = "Tiiny/SmallThinker-4BA0.6B-Instruct"
$DatasetName = "theblackcat102/evol-codealpaca-v1"
$Python = ".\.venv\Scripts\python.exe"

# 1. Config/tokenizer load smoke. This does not intentionally download full weights.
& $Python -c "from transformers import AutoConfig, AutoTokenizer; m='$ModelName'; print(AutoConfig.from_pretrained(m, trust_remote_code=True).__class__.__name__); print(AutoTokenizer.from_pretrained(m, trust_remote_code=True).__class__.__name__)"

# 2. Observer-only smoke. This may download the full model the first time it runs.
& $Python -m reap.layerwise_prune `
  --model-name $ModelName `
  --dataset-name $DatasetName `
  --prune-method reap `
  --compression-ratio 0.25 `
  --seed 42 `
  --profile false `
  --do-eval false `
  --run-observer-only true `
  --batches-per-category 1 `
  --batch-size 1 `
  --batch-group-size 1 `
  --model-max-length 128 `
  --record-pruning-metrics-only true `
  --output-file-name observations_smallthinker_smoke_1x128_reap.pt `
  --low-cpu-mem-usage true

# 3. Pruning smoke. Reuses the observer file when present and saves a small pruned checkpoint.
& $Python -m reap.layerwise_prune `
  --model-name $ModelName `
  --dataset-name $DatasetName `
  --prune-method reap `
  --compression-ratio 0.25 `
  --seed 42 `
  --profile false `
  --do-eval false `
  --batches-per-category 1 `
  --batch-size 1 `
  --batch-group-size 1 `
  --model-max-length 128 `
  --record-pruning-metrics-only true `
  --output-file-name observations_smallthinker_smoke_1x128_reap.pt `
  --low-cpu-mem-usage true `
  --overwrite-pruned-model true

# 4. Quality run template matching the intended pruning settings.
.\subarticles\smallthinker-reap-pruning\run_quality_pruning.ps1 -CompressionRatio 0.25
