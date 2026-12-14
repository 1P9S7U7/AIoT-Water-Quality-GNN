$ErrorActionPreference = 'Stop'

# Run from the repository root with .venv activated.
$seeds = 43, 44
foreach ($seed in $seeds) {
    $out = "results/seed_$seed"
    New-Item -ItemType Directory -Force $out | Out-Null
    python -m src.train --data-dir data/processed --model gru --epochs 60 --batch 32 --seed $seed --output $out
    python -m src.train --data-dir data/processed --model stgnn --epochs 60 --batch 32 --seed $seed --output $out
    python -m src.federated --data-dir data/processed --rounds 20 --clients 3 --local-epochs 3 --batch 32 --seed $seed --output $out
}

# FL ablation: five geographic clients, same total round/local-epoch budget.
$out = 'results/ablation_clients5'
New-Item -ItemType Directory -Force $out | Out-Null
python -m src.federated --data-dir data/processed --rounds 20 --clients 5 --local-epochs 3 --batch 32 --seed 42 --output $out

# EDA, persistence baseline, correlation and communication statistics.
python scripts/report_stats.py
python scripts/aggregate_results.py
Write-Host 'All additional experiments completed.'
