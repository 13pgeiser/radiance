#!/bin/bash
NAME=$1; HIP=$2; SKIP_CONV=$3
IFS=$'\t' read -r _n _h DIR OUT EXTRA <<< "$(grep -P "^$NAME\t" /tmp/night/lanes.tsv)"
LOG=/tmp/night/cpk-$NAME.log
R=/home/zee/orca/workspaces/radiance/m2xfp
if [ "$SKIP_CONV" != "skip" ]; then
  echo "$(date -Is) $NAME convert start (hip$HIP)" >> $LOG
  cd /home/zee/code/vllm/ggz14/paroquant || exit 1
  env FORCE=1 PARO_HIP_VISIBLE=$HIP PARO_NAME=paro_cnv_$NAME FT_RESULTS=$DIR OUT=$OUT $EXTRA ./stage2-m2xfp4.sh convert >> $LOG 2>&1 || { echo "$(date -Is) $NAME CONVERT FAILED" >> $LOG; exit 1; }
fi
echo "$(date -Is) $NAME pack start" >> $LOG
cd $R || exit 1
PATH=$R/build-r4d/bin:$PATH python3 tools/rad_pack_m2xfp4.py /home/zee/models/$OUT --home $R/build-r4d/radiance_home --recipe data/recipes/q38-27b-paro-m2xfp4-df2.recipe --draft /home/zee/models/hf/Qwen3.8-27B-DFlash2 -o /media/zee/ai/radiance/containers/q38-27b-m2xfp4-ft-$NAME.rad >> $LOG 2>&1 || { echo "$(date -Is) $NAME PACK FAILED" >> $LOG; exit 1; }
echo "$(date -Is) $NAME kld start" >> $LOG
cd $R/build-r4d || exit 1
HIP_VISIBLE_DEVICES=$HIP GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100 ./bin/radiance --model /media/zee/ai/radiance/containers/q38-27b-m2xfp4-ft-$NAME.rad --radiance-home radiance_home --kld-ref /home/zee/models/rad/kld-bf16 --kld-out /home/zee/models/rad/kld-$NAME-vs-bf16.json >> $LOG 2>&1
echo "$(date -Is) $NAME CHAIN DONE rc=$?" >> $LOG
