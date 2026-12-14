#!/bin/bash
# Stream the official SAIL-VOS image archives (about 181 GB) from Box and keep only the frames of the
# videos in manifest.json, as JPEGs. Nothing but the chosen frames is written to disk.
# Submit from the repository root after run_build_sailvos.sbatch. Re-running skips JPEGs already written.
#SBATCH --job-name=sailvos-images
#SBATCH --partition=mit_data_transfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=temporal_distillation/logs/%x_%j.out
#SBATCH --error=temporal_distillation/logs/%x_%j.err

set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
OUT=${SAILVOS_OUT:-temporal_distillation/data/sailvos}
PY=.venv/bin/python
LOGS=${SAILVOS_LOGS:-temporal_distillation/logs}
run_id=${SLURM_JOB_ID:-local-$$}
mkdir -p "$LOGS"
BOX=https://uofi.box.com/shared/static
TRAIN=(98e10vflopc6z6w70h6me1acv0aqn4yt.001 yrzhc8m1gbz8nkc4eiw33ucz5mck5bbc.002 u4bhab5yio7shmdewvooilrpzq9hpr6j.003
       16hnffnx10a1j8fnwddyscz7mjykrram.004 b6kyggl2qke5gpusncg7d4727w2kodrd.005 da32234yojvzd0h3h5uvsgyczyj14e79.006
       hfnmbhbwsz7vix48yxl56xwhisqfp2mh.007 c2zy7k4bthtt09ty8z1uyyofwbx5512a.008 omwdysb4nh5n4yem21s4pmbqfib0st3s.009
       vgunuka03mql6p1ihibb5zd80mhd8ayx.010 9g3yo3kn6ic4p26bb108cdved1nbvjgz.011 ii9z8pww8v50d14nrh5ifksahwksfhn4.012
       08bcxx3ew59dpuerzx68by59ia02ag29.013 m7ikjt28pdskbh05x6v8hsrtyptv3enj.014 wwa4gevipnqen6tg2jlbwtc8rk5fln26.015
       uazawpln7k14yj59cvc5b6fq3v246tsb.016 3jzrhnq8myamqidksonmr780mnc5dx6c.017)
VAL=(ah5sj80zxa71mqdde46g52whlyqi2tp8.001 389bubh56rc99zc214a3twzu73mhmuk8.002 r5czz4ahvgy3yqj6c9sawbfi2z7ref9s.003
     ra9ba6j9f0ihljvkt89ujwovkbrqslwc.004 r844e898jbfit520ptvhpbrhqbd7fjr2.005)

stream() {  # Concatenate the tar parts in order, as `cat sailvos_*.tar.* | tar xf -` would.
    for part in "$@"; do curl -sSfL --retry 5 "$BOX/$part"; done
}
extract() {
    local name=$1; shift
    stream "$@" | $PY -m temporal_distillation.build_sailvos extract-images --output "$OUT" --workers 3 \
        > "$LOGS/sailvos-images-$name-$run_id.log" 2>&1
}

extract val "${VAL[@]}" & val=$!
extract train "${TRAIN[@]}" & train=$!
status=0
wait $val || { echo "val stream failed; see $LOGS/sailvos-images-val-$run_id.log"; status=1; }
wait $train || { echo "train stream failed; see $LOGS/sailvos-images-train-$run_id.log"; status=1; }
if (( status == 0 )); then
    $PY -m temporal_distillation.build_sailvos verify --output "$OUT"
fi
exit $status
