#!/usr/bin/env bash
# Run from the Ubuntu repo root. Both hosts use the same absolute job directory.
set -eo pipefail
job=${1:?job directory}
peer=${2:?SSH host alias}
source /opt/ros/humble/setup.bash
source robotlab_ws/install/setup.bash
export ROS_DOMAIN_ID=92 ROS_LOCALHOST_ONLY=1 ROS_LOG_DIR="$job/ros"
export PYTHONPATH="$PWD/shared/edgevla_runtime:$PWD/libero_ws:$PYTHONPATH"
export MUJOCO_GL=egl NUMBA_CACHE_DIR=/tmp/numba-libero MPLCONFIGDIR=/tmp/mpl-libero
ssh "$peer" "cd $job/repo && echo \$\$ > ../server.pid && exec env HF_HUB_OFFLINE=1 PYTHONPATH=spark_inference:shared/edgevla_runtime:runs/task11/smol_profile_r1:runs/task12/smol_ablation_r1 ~/Desktop/lby/spark/act_env/bin/python -u runs/task13/smol_online_r1/serve.py --config ../server.yaml" > "$job/server.log" 2>&1 &
server=$!
bridge=''
cleanup() {
  if [[ -n "$bridge" ]]; then kill -INT -- "-$bridge" 2>/dev/null || true; wait "$bridge" || true; fi
  if kill -0 "$server" 2>/dev/null; then
    ssh -n "$peer" "cd $job && kill -TERM \$(cat server.pid)" || true
  fi
  wait "$server" || true
}
trap cleanup EXIT
for i in {1..160}; do rg -q '^READY' "$job/server.log" && break; kill -0 "$server" || exit 1; sleep 1; done
rg '^READY' "$job/server.log"
while read -r mode; do
  cfg="$job/$mode.yaml"
  [[ "$mode" =~ ^[0-9]_(base|plain)_(immediate|idle)$ ]]
  if [[ -e "$job/runs/$mode/libero.csv" ]]; then continue; fi
  IFS=_ read -r state arm gate <<< "$mode"
  ssh -n "$peer" "echo $arm > $job/arm"
  setsid ros2 launch panda_mock bringup.launch.py config:="$cfg" > "$job/ros_$mode.log" 2>&1 &
  bridge=$!
  for i in {1..20}; do rg -q 'READY.*session' "$job/ros_$mode.log" && break; sleep 1; done
  rg -q 'READY.*session' "$job/ros_$mode.log"
  timeout -s INT -k 10 160 ~/miniconda3/envs/libero/bin/python -u -m libero_simulator.simulator_runner --config "$cfg" > "$job/libero_$mode.log" 2>&1 || { tail -20 "$job/libero_$mode.log"; exit 1; }
  kill -INT -- "-$bridge"
  wait "$bridge" || true
  bridge=''
  rg '^ACTIVE ' "$job/server.log" | tail -1 | grep -qx "ACTIVE $arm"
  echo "$mode"
  tail -1 "$job/runs/$mode/libero.csv"
done < "$job/order.txt"
