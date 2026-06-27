param(
  [string]$CompressionRatio = "0.25",
  [switch]$ObserverOnly,
  [switch]$OverwriteObservations,
  [switch]$OverwritePrunedModel
)

$ErrorActionPreference = "Stop"

$ModelName = "Tiiny/SmallThinker-4BA0.6B-Instruct"
$DatasetName = "theblackcat102/evol-codealpaca-v1"
$OutputFileName = "observations_smallthinker_128x2048_reap.pt"
$Python = ".\.venv\Scripts\python.exe"

$RunArgs = @(
  "-m", "reap.layerwise_prune",
  "--model-name", $ModelName,
  "--dataset-name", $DatasetName,
  "--prune-method", "reap",
  "--compression-ratio", $CompressionRatio,
  "--seed", "42",
  "--profile", "false",
  "--do-eval", "false",
  "--batches-per-category", "128",
  "--batch-size", "1",
  "--batch-group-size", "8",
  "--model-max-length", "2048",
  "--truncate", "false",
  "--renormalize-router-weights", "true",
  "--record-pruning-metrics-only", "true",
  "--output-file-name", $OutputFileName,
  "--low-cpu-mem-usage", "true"
)

if ($ObserverOnly) {
  $RunArgs += @("--run-observer-only", "true")
}

if ($OverwriteObservations) {
  $RunArgs += @("--overwrite-observations", "true")
}

if ($OverwritePrunedModel) {
  $RunArgs += @("--overwrite-pruned-model", "true")
}

Write-Host "Running SmallThinker REAP pruning"
Write-Host "Model: $ModelName"
Write-Host "Dataset: $DatasetName"
Write-Host "Compression ratio: $CompressionRatio"
Write-Host "Observer file: $OutputFileName"
Write-Host "Observer only: $ObserverOnly"

& $Python @RunArgs
