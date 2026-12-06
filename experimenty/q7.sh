#!/bin/bash
# fronta kola 7: riadok "vystup|prikaz"; preskoci hotove; max MAXJ python uloh naraz; log vedla vystupu
MAXJ=${MAXJ:-4}
while IFS='|' read -r out cmd; do
  [ -z "$out" ] && continue
  [ -e "$out" ] && continue
  pgrep -f -- "^python3 .*${cmd##*python3 }$" >/dev/null && continue
  while [ $(pgrep -fc "^python3 [a-z0-9_]+\.py") -ge $MAXJ ]; do sleep 20; done
  echo "$(date +%H:%M) start $out"
  nohup bash -c "$cmd" > "$(dirname "$out")/log_$(basename "$out").txt" 2>&1 &
  sleep 5
done < "$1"
wait
echo "$(date +%H:%M) fronta hotova"
