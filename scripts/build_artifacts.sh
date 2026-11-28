#!/usr/bin/env bash
# Builds every derived result and the submission ZIP from the full log.
# Run from scripts/ with the venv active:   bash build_artifacts.sh
# Needs ../results/runs.sqlite (the full log from the grid run).
set -euo pipefail
cd "$(dirname "$0")"
python -m harness.export_results --db ../results/runs.sqlite --out ../results
python -m harness.summarize --db ../results/runs_lite.sqlite --csv-dir ../results > ../results/summary.txt
python -m harness.bootstrap_gaps --db ../results/runs_lite.sqlite > ../results/bootstrap_gaps.txt
python -m harness.bootstrap_metrics --db ../results/runs_lite.sqlite > ../results/bootstrap_metrics.txt
python -m harness.task_flips --db ../results/runs_lite.sqlite > ../results/task_flips.txt
python -m harness.make_figures --cells ../results/summary_cells.csv --out ../results/figures
python -m harness.make_tables --results ../results --out ../report/tables
mkdir -p ../report/figures && cp ../results/figures/*.pdf ../report/figures/
cd ..
COMMIT=$(git rev-parse --short HEAD)
OUT=Dinesh_Nischal_Artifacts.zip
rm -f "$OUT"
git ls-files > /tmp/artifact_files.txt
for f in results/runs_lite.sqlite results/task_runs.csv results/model_usage.csv results/summary.txt \
         results/task_flips.txt results/bootstrap_gaps.txt results/bootstrap_metrics.txt; do
  echo "$f" >> /tmp/artifact_files.txt
done
ls results/figures/* >> /tmp/artifact_files.txt
sort -u /tmp/artifact_files.txt | zip -q "$OUT" -@
echo "$COMMIT" > /tmp/COMMIT.txt && zip -qj "$OUT" /tmp/COMMIT.txt
echo "built $OUT from commit $COMMIT ($(du -h "$OUT" | cut -f1))"
