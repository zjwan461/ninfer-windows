#!/bin/bash
# Identical-pair check with a hard guard against empty/cancelled responses, which compare equal and
# have produced false "SAME" results twice.
export LD_LIBRARY_PATH=/workspaces/tools/ffmpeg/lib
B=/workspaces/ninfer-sm89-windows/repo/build-verify/apps
M=/tmp/qwen4-models/qwen4_35b_a3b_q4e_q8.ninfer
label=$1; shift
p=$(pgrep -x ninfer-serve); [ -n "$p" ] && kill -9 $p; sleep 3
setsid nohup env LD_LIBRARY_PATH=$LD_LIBRARY_PATH $B/ninfer-serve $M --max-context 8192 \
  --port 8099 --host 127.0.0.1 --kv-dtype bf16 --max-concurrency 2 --greedy \
  --default-max-tokens 40 "$@" > /tmp/srv_$label.log 2>&1 < /dev/null & disown
sleep 8
for i in $(seq 1 60); do s=$(curl -s -m 3 -o /dev/null -w "%{http_code}" http://127.0.0.1:8099/health); [ "$s" = "200" ] && break; sleep 8; done
R(){ curl -s -m 900 http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' -d @$1 > $2; }
R /tmp/req_b.json /tmp/${label}_s.json
R /tmp/req_b.json /tmp/${label}_1.json & R /tmp/req_b.json /tmp/${label}_2.json & wait
python3 - "$label" <<'PY'
import json,sys
lab=sys.argv[1]
def t(p):
    d=json.load(open(p));m=d['choices'][0]['message']
    return (m.get('reasoning_content') or '')+(m.get('content') or '')
a,b,c=t(f'/tmp/{lab}_s.json'),t(f'/tmp/{lab}_1.json'),t(f'/tmp/{lab}_2.json')
if min(len(a),len(b),len(c))==0:
    print(f'{lab}: INVALID (empty response: {len(a)}/{len(b)}/{len(c)}) - comparison meaningless')
else:
    print(f'{lab}: len {len(a)}/{len(b)}/{len(c)} | lane1==lane2 {"SAME" if b==c else "DIFFER"} '
          f'| serial==lane1 {"SAME" if a==b else "DIFFER"} | serial==lane2 {"SAME" if a==c else "DIFFER"}')
PY
