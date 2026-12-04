#!/bin/bash
# fronta: riadok "vystupny_subor|prikaz"; preskoci hotove, max 4 naraz; po restarte staci spustit znova
cd "$(dirname "$0")"
MAXJ=${MAXJ:-4}
while IFS='|' read -r out cmd; do
  [ -z "$out" ] && continue
  [ -e "$out" ] && continue
  pgrep -f -- "$cmd" >/dev/null && continue
  while [ $(pgrep -fc "python3 (train_p2|meta_cal|botrun|exitprofit)") -ge $MAXJ ]; do sleep 20; done
  echo "$(date +%H:%M) start $out"
  nohup bash -c "$cmd" > "log_$(basename "$out").txt" 2>&1 &
  sleep 5
done < "$1"
wait
echo "$(date +%H:%M) fronta hotova"
