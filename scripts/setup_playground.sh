#!/usr/bin/env bash
# MuJoCo Playground (DMC + joystick locomotion) env: hsplayground.
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/source_common.sh"
export PIP_CONSTRAINT=$SCRIPT_DIR/pip_constraints.txt

MUJOCO_PLAYGROUND_COMMIT=124a73fa3303f75a62f8fe04d329b829ed0ebdfb
JAX_VERSION=0.6.0
# mujoco-mjx bundles mujoco_warp, which targets one warp release; newer mujoco needs warp>=1.15.
MUJOCO_VERSION=3.9.0
WARP_LANG_VERSION=1.12.0

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hsplayground}
SETUP_ID=playground-${MUJOCO_PLAYGROUND_COMMIT:0:8}_mujoco-${MUJOCO_VERSION}_jax-${JAX_VERSION}
SENTINEL_FILE=$WORKSPACE_DIR/.env_setup_finished_${CONDA_ENV_NAME}_${SETUP_ID}
echo "conda environment name is set to: $CONDA_ENV_NAME"

if [[ ! -f $SENTINEL_FILE ]]; then
  hef_ensure_holosoma
  hef_ensure_conda
  hef_activate_env 3.11 libstdcxx-ng ffmpeg
  hef_install_holosoma
  hef_install_extension

  hef_checkout "$WORKSPACE_DIR/mujoco_playground" https://github.com/google-deepmind/mujoco_playground.git \
    "$MUJOCO_PLAYGROUND_COMMIT"
  pip install -e "$WORKSPACE_DIR/mujoco_playground" "mujoco==$MUJOCO_VERSION" "mujoco-mjx==$MUJOCO_VERSION"
  pip install "jax[cuda12]==$JAX_VERSION" "flax<0.12"
  pip install --force-reinstall --no-deps "warp-lang==$WARP_LANG_VERSION"

  echo "Validating Playground installation..."
  hef_check_torch
  python - <<'EOF'
import jax
from mujoco_playground import registry
print(f"jax {jax.__version__}, devices: {jax.devices()}")
env = registry.load("CartpoleBalance")
state = jax.jit(env.reset)(jax.random.PRNGKey(0))
print(f"CartpoleBalance reset ok, obs shape: {state.obs.shape}")
EOF

  touch "$SENTINEL_FILE"
fi

echo "Playground environment ready. Activate: source scripts/source_playground_setup.sh"
