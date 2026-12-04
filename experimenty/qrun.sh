#!/bin/bash
# spusta riadky fronty, ked bezi menej nez 4 treningy
cd "$(dirname "$0")"
while read -r line; do
  [ -z "$line" ] && continue
  while [ $(pgrep -fc "python3 train_p2.py") -ge 4 ]; do sleep 30; done
  ./runp3.sh $line &
  sleep 20
done < "$1"
wait
