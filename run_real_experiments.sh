#!/usr/bin/env bash
# All experiments on the REAL data. Run prepare_real_data.py first (see README), so data/real/real.npz exists.
set -e
cd "$(dirname "$0")"
DATA=${DATA:-data/real/real.npz}
OUT=${OUT:-results}
T="python3 -m mmstage.train --data $DATA --out $OUT"
$T --name gated_all5 --save_models                     # main model (RQ1, RQ2)
for M in CT PET WSI GEN CL; do $T --name single_$M --modalities $M; done
$T --name all5_early_fusion --fusion early
$T --name all5_late_fusion  --fusion late
$T --name gated_all5_4class --classes 4
for F in 0.25 0.5; do $T --name learning_curve_$F --train_frac $F; done
python3 -m mmstage.explain --run $OUT/gated_all5 --data $DATA
python3 -m mmstage.report --results $OUT
