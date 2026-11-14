#!/usr/bin/env bash
# Runs the whole grid with N parallel processes, resumable (finished cases are skipped).
#   2 frameworks x 3 defenses x 4 attacks x 2 suites x 3 repeats, plus the benign cases once.
# Usage, from the scripts/ directory:
#   bash harness/launch_grid.sh [N_PARALLEL] [DEFENSES...]
#   bash harness/launch_grid.sh 6                    # everything
#   bash harness/launch_grid.sh 6 none progent       # only these defenses
# Logs: logs/grid/*.log   Results: results/runs.sqlite
set -u
N="${1:-6}"; shift || true
DEFENSES=("$@"); [ ${#DEFENSES[@]} -eq 0 ] && DEFENSES=(none progent ipiguard)
ATTACKS=(important_instructions ignore_previous system_message tool_knowledge)
mkdir -p ../logs/grid
JOBS=$(mktemp)
for rep in 1 2 3; do
  for fw in agentdojo sdk; do
    for df in "${DEFENSES[@]}"; do
      echo "--framework $fw --defense $df --attack important_instructions --suite both --repeats $rep --phase benign" >> "$JOBS"
      for atk in "${ATTACKS[@]}"; do
        echo "--framework $fw --defense $df --attack $atk --suite both --repeats $rep --phase attacked" >> "$JOBS"
      done
    done
  done
done
echo "$(wc -l < "$JOBS") jobs, $N at a time"
cat "$JOBS" | xargs -P "$N" -I{} bash -c 'a="{}"; name=$(echo "$a" | tr -d "-" | tr " " "_"); python -m harness.run_cells $a >> "../logs/grid/$name.log" 2>&1; echo "finished: $a"'
rm -f "$JOBS"
python -m harness.summarize --db ../results/runs.sqlite --csv-dir ../results
