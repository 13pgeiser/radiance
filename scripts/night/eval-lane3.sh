#!/bin/bash
LOG=/tmp/night/eval.log
cd /home/zee/orca/workspaces/radiance/m2xfp/build-r4d
pkill -f 'bin/radianc[e].*39476' 2>/dev/null; sleep 2
HIP_VISIBLE_DEVICES=2 GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100 nohup ./bin/radiance \
  --model /media/zee/ai/radiance/containers/q38-27b-m2xfp4.rad \
  --radiance-home radiance_home --host 127.0.0.1 --port 39476 \
  --max-num-seqs 16 --max-model-len 16384 > /tmp/night/eval-serve.log 2>&1 &
SPID=$!
for i in $(seq 1 180); do curl -sf :39476/health >/dev/null 2>&1 && break; sleep 5; done
curl -sf :39476/health >/dev/null 2>&1 || { echo "$(date -Is) SERVE FAILED (host)" >> $LOG; exit 1; }
echo "$(date -Is) healthy (host, hip2)" >> $LOG
python3 /tmp/night/gsm8k1.py 200 39476 /home/zee/models/rad/gsm8k-m2xfp4-rtn.json >> $LOG 2>&1
python3 /tmp/night/conc.py 39476 >> $LOG 2>&1
kill $SPID 2>/dev/null
echo "$(date -Is) EVAL DONE (hip2 free)" >> $LOG
