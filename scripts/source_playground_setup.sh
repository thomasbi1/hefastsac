#!/bin/bash
if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
elif [ -n "${ZSH_VERSION}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd )
fi

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hsplayground}
source "${SCRIPT_DIR}/source_common.sh"
source "${CONDA_ROOT}/bin/activate" "$CONDA_ENV_NAME"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${CONDA_ROOT}/envs/$CONDA_ENV_NAME/lib

# JAX (physics) and PyTorch (learner) share the GPU: cap JAX at half of it and grow its pool on demand,
# since the joystick tasks' replay buffers need more than the other half of a 24 GB GPU.
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.5}
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
export MUJOCO_GL=${MUJOCO_GL:-egl}

if python -c "import mujoco_playground" 2>/dev/null; then
    echo "Playground env active (jax $(python -c 'import jax; print(jax.__version__)'))"
else
    echo "Warning: Playground environment activation may have issues"
fi
