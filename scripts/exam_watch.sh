#!/bin/sh
# Exam frontier watcher (2026-12-09): every 20 min until 16:00, re-download the 15 best-scoring
# public notebooks, merge them with our current best (shortest valid program per puzzle), and
# submit if the merged score is lower. Every step is logged to runs/exam/watch.log.
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
cd "$(dirname "$0")/.."
BEST=submissions/exam_best.csv
[ -f "$BEST" ] || cp submissions/exam_merge_v2.csv "$BEST"
LOG=runs/exam/watch.log
while [ "$(date +%H%M)" -lt 1600 ]; do
  stamp=$(date +%H%M)
  dir=../santa_public_1pm/watch_$stamp
  mkdir -p "$dir"
  timeout 120 uvx --with six kaggle kernels list --competition santa-2026 --sort-by scoreAscending --page-size 15 -v 2>/dev/null \
    | grep -v "^ref" | cut -d, -f1 | grep "/" > "$dir/kernels.txt"
  cat "$dir/kernels.txt" | xargs -P 8 -I{} sh -c 'd='"$dir"'/$(echo {} | tr "/" "_"); mkdir -p "$d"; timeout 240 uvx --with six kaggle kernels output "{}" -p "$d" >/dev/null 2>&1; find "$d" -type f ! -name "*.csv" -delete'
  files=""
  for f in $(find "$dir" -name "*.csv" -size +100k); do
    h=$(head -1 "$f" | tr -d '\r\357\273\277')
    [ "$h" = "id,program" ] && files="$files $f"
  done
  old=$(.venv/Scripts/python scripts/score.py "$BEST" | sed -n 's/.*score=\([0-9,]*\).*/\1/p' | tr -d ,)
  .venv/Scripts/python scripts/merge.py "$BEST" $files -o submissions/exam_watch_tmp.csv >> "$LOG" 2>&1
  new=$(.venv/Scripts/python scripts/score.py submissions/exam_watch_tmp.csv | sed -n 's/.*score=\([0-9,]*\).*/\1/p' | tr -d ,)
  echo "$(date +%H:%M) old=$old new=$new files=$(echo $files | wc -w)" >> "$LOG"
  if [ -n "$new" ] && [ "$new" -lt "$old" ]; then
    cp submissions/exam_watch_tmp.csv "$BEST"
    timeout 200 uvx --with six kaggle competitions submit santa-2026 -f "$BEST" \
      -m "exam $(date +%H:%M): merge with public notebooks re-pulled at $(date +%H:%M), local $new" >> "$LOG" 2>&1
  fi
  sleep 1200
done
echo "$(date +%H:%M) watcher done" >> "$LOG"
