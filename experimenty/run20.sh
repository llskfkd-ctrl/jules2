#!/bin/bash
# kolo 7: po dokonceni treningu variantu spusti gs6 nad zoznamom specifikacii. run20.sh <adresar variantu> <json> <seed>
D=$1; J=$2; S=$3; R=/tmp/claude-0/s/434271358009/scratchpad/tf20
cd $D/experimenty
until [ -e P2_b$S.pkl -a -e $R/M15i/experimenty/htf_$S.pkl -a -e xm_$S.pkl ] && { [ -e patm_cand2_$S.pkl ] || grep -sq "patm_cand2_$S" $R/skip_patm.txt; }; do sleep 60; done
[ -e htf_$S.pkl ] || cp $R/M15i/experimenty/htf_$S.pkl .
GS6_FROM=2012-03 GS6_TO=2026-11 GS6_SPLIT=2019-07 GS6_BLOCKS=2012-03,2017-01,2022-01 python3 gs6.py $S list $J > log_gs6_$(basename $J .json)_$S.txt 2>&1
