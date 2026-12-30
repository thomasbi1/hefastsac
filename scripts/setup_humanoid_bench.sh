#!/usr/bin/env bash
# HumanoidBench env: hshumanoidbench (CPU MuJoCo simulation, GPU learner).
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/source_common.sh"
export PIP_CONSTRAINT=$SCRIPT_DIR/pip_constraints.txt

HUMANOID_BENCH_COMMIT=cb1189039151c8aadaaa987b442da54383c87fab

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hshumanoidbench}
SENTINEL_FILE=$WORKSPACE_DIR/.env_setup_finished_${CONDA_ENV_NAME}_humanoid_bench-${HUMANOID_BENCH_COMMIT:0:8}
echo "conda environment name is set to: $CONDA_ENV_NAME"

if [[ ! -f $SENTINEL_FILE ]]; then
  hef_ensure_holosoma
  hef_ensure_conda
  hef_activate_env 3.10 libstdcxx-ng ffmpeg
  hef_install_holosoma
  hef_install_extension

  HB_DIR=$WORKSPACE_DIR/humanoid_bench
  hef_checkout "$HB_DIR" https://github.com/carlosferrazza/humanoid-bench.git "$HUMANOID_BENCH_COMMIT"
  # Drop the torch==2.3.1 pin (the env keeps torch 2.7) and move to gymnasium 1.x for AsyncVectorEnv's
  # SameStep autoreset.
  sed -i '/"torch==2.3.1",/d' "$HB_DIR/setup.py"
  sed -i 's/"gymnasium==0.29.1"/"gymnasium>=1.1,<2"/' "$HB_DIR/setup.py"
  # Create the offscreen viewer only for render_mode="human": headless AsyncVectorEnv workers would
  # otherwise exhaust the EGL context pool (mujoco 0x8cdd).
  sed -i 's/if self._env.render_mode is not None:/if self._env.render_mode == "human":/' \
    "$HB_DIR/humanoid_bench/tasks.py"
  pip install -e "$HB_DIR"

  echo "Validating HumanoidBench installation..."
  export MUJOCO_GL=${MUJOCO_GL:-egl}
  hef_check_torch
  python - <<'EOF'
import gymnasium as gym
import humanoid_bench  # noqa: F401  (registers the tasks)
env = gym.make("h1-walk-v0")
obs, _ = env.reset(seed=0)
print(f"gymnasium {gym.__version__}: h1-walk-v0 reset ok, obs {obs.shape}, act {env.action_space.shape}")
env.close()
EOF

  touch "$SENTINEL_FILE"
fi

echo "HumanoidBench environment ready. Activate: source scripts/source_humanoid_bench_setup.sh"
