#!/bin/bash
# fronta kola 6: riadok "vystup|prikaz"; preskoci hotove; max MAXJ python uloh naraz (vratane train_p2)
cd "$(dirname "$0")"
MAXJ=${MAXJ:-4}
while IFS='|' read -r out cmd; do
  [ -z "$out" ] && continue
  [ -e "$out" ] && continue
  pgrep -f -- "$cmd$" >/dev/null && continue
  while [ $(pgrep -fc "python3 (train_p2|patmodel2|htf_models|gs6|xmodels|botrun6)") -ge $MAXJ ]; do sleep 20; done
  echo "$(date +%H:%M) start $out"
  nohup bash -c "$cmd" > "log_$(basename "$out").txt" 2>&1 &
  sleep 5
done < "$1"
wait
echo "$(date +%H:%M) fronta hotova"
