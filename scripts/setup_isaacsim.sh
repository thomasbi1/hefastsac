#!/usr/bin/env bash
# IsaacLab env: upstream holosoma's setup_isaacsim.sh builds hssim (Isaac Sim, Isaac Lab core, holosoma);
# this adds the extension and Isaac Lab's task registry on top.
set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
source "$SCRIPT_DIR/source_common.sh"
export PIP_CONSTRAINT=$SCRIPT_DIR/pip_constraints.txt
# Upstream's setup imports isaacsim, which otherwise stops at the interactive EULA prompt.
export OMNI_KIT_ACCEPT_EULA=${OMNI_KIT_ACCEPT_EULA:-1}

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hssim}

hef_ensure_holosoma
source "$HOLOSOMA_ROOT/scripts/versions.sh"
SENTINEL_FILE=$WORKSPACE_DIR/.env_setup_finished_${CONDA_ENV_NAME}_${ISAACSIM_SETUP_ID}_hefastsac

if [[ ! -f $SENTINEL_FILE ]]; then
  CONDA_ENV_NAME=$CONDA_ENV_NAME bash "$HOLOSOMA_ROOT/scripts/setup_isaacsim.sh"
  source "$CONDA_ROOT/bin/activate" "$CONDA_ENV_NAME"
  hef_install_extension
  # Same runtime constraints as upstream's own Isaac Lab installs.
  pip install -c "$HOLOSOMA_ROOT/scripts/isaacsim_constraints.txt" -e "$WORKSPACE_DIR/IsaacLab/source/isaaclab_tasks"

  echo "Validating IsaacLab installation..."
  hef_check_torch
  python -c "import importlib.util as u; assert u.find_spec('isaacsim') and u.find_spec('isaaclab_tasks')"

  touch "$SENTINEL_FILE"
fi

echo "IsaacLab environment ready. Activate: source scripts/source_isaacsim_setup.sh"
