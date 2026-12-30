#!/usr/bin/env bash
# ManiSkill3 env: hsmaniskill. Validation renders on the GPU (SAPIEN needs the NVIDIA Vulkan driver);
# MANISKILL_RENDER_BACKEND=cpu validates with software rendering instead.
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/source_common.sh"
export PIP_CONSTRAINT=$SCRIPT_DIR/pip_constraints.txt

MANISKILL_VERSION=3.0.0b21
RENDER_BACKEND=${MANISKILL_RENDER_BACKEND:-gpu}

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hsmaniskill}
SENTINEL_FILE=$WORKSPACE_DIR/.env_setup_finished_${CONDA_ENV_NAME}_mani_skill-${MANISKILL_VERSION}
echo "conda environment name is set to: $CONDA_ENV_NAME"

has_gpu_vulkan() {
  PATH=$PATH:/sbin:/usr/sbin ldconfig -p | grep -q libGLX_nvidia.so.0
}

if [[ ! -f $SENTINEL_FILE ]]; then
  if [[ $RENDER_BACKEND == gpu ]] && ! has_gpu_vulkan; then
    echo "ERROR: ManiSkill's GPU rendering needs the NVIDIA Vulkan driver (libGLX_nvidia.so.0). Install the"
    echo "libnvidia-gl package of your NVIDIA driver (libnvidia-gl-<branch>, or libnvidia-gl-<branch>-server for a"
    echo "server driver) and rerun, or render on the CPU (software Vulkan, e.g. mesa-vulkan-drivers):"
    echo "    MANISKILL_RENDER_BACKEND=cpu bash scripts/setup_maniskill.sh   # and train with --env.render-backend cpu"
    exit 1
  fi
  hef_ensure_holosoma
  hef_ensure_conda
  hef_activate_env 3.11 libstdcxx-ng ffmpeg vulkan-tools
  hef_install_holosoma
  hef_install_extension
  pip install "mani_skill==$MANISKILL_VERSION"

  echo "Validating ManiSkill installation (render backend: $RENDER_BACKEND)..."
  hef_check_torch
  MS_SKIP_ASSET_DOWNLOAD_PROMPT=1 python - "$RENDER_BACKEND" <<'EOF'
import sys
import gymnasium as gym
import mani_skill.envs  # noqa: F401  (registers the tasks)
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
env = gym.make("PickCube-v1", num_envs=4, obs_mode="state", sim_backend="physx_cuda", render_backend=sys.argv[1])
env = ManiSkillVectorEnv(env, 4, ignore_terminations=True, record_metrics=True)
obs, _ = env.reset(seed=0)
print(f"PickCube-v1 reset ok, obs {tuple(obs.shape)} on {obs.device}")
env.close()
EOF

  touch "$SENTINEL_FILE"
fi

echo "ManiSkill environment ready. Activate: source scripts/source_maniskill_setup.sh"
