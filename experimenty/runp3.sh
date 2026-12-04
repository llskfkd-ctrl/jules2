#!/bin/bash
cd "$(dirname "$0")"; tag=$1; shift
env "$@" python3 train_p2.py $PWD/base.env $tag $(printf '%s\n' "$@" | grep -vE '^(META_ONLY5|PATTERNS|PATTERNS_ALL)=') > logp3_$tag.txt 2>&1
