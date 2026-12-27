#!/usr/bin/env bash
set -euo pipefail

cd /root/neural_ptm_exp
PY=/root/miniconda3/bin/python
mkdir -p logs

echo "[$(date '+%H:%M:%S')] Launching 7 parallel deep-study shards on RTX 4090 D..."

# Study 1 (4 tasks x 6 models x 5 seeds = 120 models!)
$PY exp_deep1_chomsky_rbptm.py --tasks unmarked_pal --steps 800 --batch_size 64 --seeds 0 1 2 3 4 --out /root/neural_ptm_exp/results_d1_pal.json > logs/d1_pal.log 2>&1 &
P1=$!

$PY exp_deep1_chomsky_rbptm.py --tasks unmarked_copy --steps 800 --batch_size 64 --seeds 0 1 2 3 4 --out /root/neural_ptm_exp/results_d1_copy.json > logs/d1_copy.log 2>&1 &
P2=$!

$PY exp_deep1_chomsky_rbptm.py --tasks ambig_mix --steps 900 --batch_size 64 --seeds 0 1 2 3 4 --out /root/neural_ptm_exp/results_d1_mix.json > logs/d1_mix.log 2>&1 &
P3=$!

$PY exp_deep1_chomsky_rbptm.py --tasks cross_serial_nl --steps 900 --batch_size 64 --seeds 0 1 2 3 4 --out /root/neural_ptm_exp/results_d1_cs.json > logs/d1_cs.log 2>&1 &
P4=$!

# Study 2 (Ablations [3 seeds], Wall-Clock Complexity Scaling, Extreme L=160 Extrapolation, White-Box Trace)
$PY exp_deep2_ablations_mechanistics.py --steps 750 --seeds 0 1 2 --out /root/neural_ptm_exp/results_deep2_ablations.json > logs/d2_ab.log 2>&1 &
P5=$!

# Study 3 (Natural-Language Bridge: Oracle-RB-PTM on 100% Shortcut-Free SynSem-DualOOD + Unbracketed Garden-Path, 5 seeds!)
$PY exp_deep3_oracle_rbptm_nl.py --tasks synsem --steps 1000 --seeds 0 1 2 3 4 --out /root/neural_ptm_exp/results_d3_synsem.json > logs/d3_synsem.log 2>&1 &
P6=$!

$PY exp_deep3_oracle_rbptm_nl.py --tasks garden_path --steps 1000 --seeds 0 1 2 3 4 --out /root/neural_ptm_exp/results_d3_gp.json > logs/d3_gp.log 2>&1 &
P7=$!

echo "Started PIDs: $P1 $P2 $P3 $P4 $P5 $P6 $P7"

FAIL=0
for pid in $P1 $P2 $P3 $P4 $P5 $P6 $P7; do
    if ! wait "$pid"; then
        echo "Shard PID $pid FAILED!"
        FAIL=1
    fi
done

echo "[$(date '+%H:%M:%S')] All 7 deep shards exited (FAIL=$FAIL). Merging JSONs..."

$PY - << 'EOF'
import json, os

# Merge Study 1 (4 tasks)
d1_files = ["results_d1_pal.json", "results_d1_copy.json", "results_d1_mix.json", "results_d1_cs.json"]
d1_merged = None
for fn in d1_files:
    if os.path.exists(fn):
        d = json.load(open(fn))
        if d1_merged is None:
            d1_merged = dict(d)
            d1_merged["tasks"] = dict(d["tasks"])
        else:
            d1_merged["tasks"].update(d["tasks"])
if d1_merged:
    json.dump(d1_merged, open("results_deep1_chomsky.json", "w"), indent=2)
    print("Merged -> results_deep1_chomsky.json")

# Merge Study 3 (2 NL benchmarks)
d3_files = ["results_d3_synsem.json", "results_d3_gp.json"]
d3_merged = None
for fn in d3_files:
    if os.path.exists(fn):
        d = json.load(open(fn))
        if d3_merged is None:
            d3_merged = dict(d)
            d3_merged["benchmarks"] = dict(d["benchmarks"])
        else:
            d3_merged["benchmarks"].update(d["benchmarks"])
if d3_merged:
    json.dump(d3_merged, open("results_deep3_oracle_nl.json", "w"), indent=2)
    print("Merged -> results_deep3_oracle_nl.json")
EOF

echo "[$(date '+%H:%M:%S')] ALL_DEEP_STUDIES_DONE (FAIL=$FAIL)"
exit $FAIL
