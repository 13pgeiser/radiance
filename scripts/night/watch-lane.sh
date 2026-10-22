#!/bin/bash
NAME=$1; CTR=paro_s2_$NAME
IFS=$'\t' read -r _name HIP DIR OUT EXTRA <<< "$(grep -P "^$NAME\t" /tmp/night/lanes.tsv)"
LOG=/tmp/night/watch-$NAME.log; : >> $LOG
last=""; since=$(date +%s); up=0
while :; do
  n=$(ls $DIR/Qwen3.8-27B-fp16/*.pt 2>/dev/null | wc -l)
  lb=$(docker logs $CTR 2>&1 | wc -c)
  io=$(docker exec $CTR sh -c 'awk "/^rchar/{print \$2}" /proc/1/io' 2>/dev/null)
  fp="$n:$lb:${io:-0}"; now=$(date +%s)
  [ "$fp" != "$last" ] && { last=$fp; since=$now; }
  cap=$(docker logs $CTR 2>&1 | grep -ac "Capturing original"); opt=$(docker logs $CTR 2>&1 | grep -ac "Optimizing layer")
  echo "$(date -Is) $NAME files=$n idle=$(( (now-since)/60 ))m" >> $LOG
  [ "$n" -ge 400 ] && { echo "$(date -Is) $NAME COMPLETE" >> $LOG; break; }
  docker ps --filter name=$CTR --format '{{.ID}}' | grep -q . && up=1
  if [ "$up" = 0 ] && [ $(( now - since )) -lt 420 ]; then sleep 60; continue; fi
  if ! docker ps --filter name=$CTR --format '{{.ID}}' | grep -q .; then
    echo "$(date -Is) $NAME gone -> relaunch" >> $LOG
  else
    thresh=15; [ "$cap" = "0" ] && [ "$opt" = "0" ] && thresh=45
    if [ $(( (now-since)/60 )) -lt $thresh ]; then sleep 90; continue; fi
    docker exec $CTR /src/.pyspy/bin/py-spy dump --pid 1 > /tmp/ft-hang-$NAME-$(date +%H%M%S).txt 2>&1
    echo "$(date -Is) $NAME FROZEN -> dump+relaunch" >> $LOG
    docker rm -f $CTR >/dev/null 2>&1; sleep 8
  fi
  cd /home/zee/code/vllm/ggz14/paroquant && env FORCE=1 PARO_HIP_VISIBLE=$HIP FT_EPOCHS=1 PARO_ROT_KERNEL=1 $EXTRA \
    PARO_NAME=$CTR FT_RESULTS=$DIR OUT=$OUT setsid nohup ./stage2-m2xfp4.sh finetune >> /tmp/ft-$NAME.log 2>&1 < /dev/null &
  sleep 300
done
