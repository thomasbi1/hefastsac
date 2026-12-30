#!/bin/bash
if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
elif [ -n "${ZSH_VERSION}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd )
fi

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hshumanoidbench}
source "${SCRIPT_DIR}/source_common.sh"
source "${CONDA_ROOT}/bin/activate" "$CONDA_ENV_NAME"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${CONDA_ROOT}/envs/$CONDA_ENV_NAME/lib

export MUJOCO_GL=${MUJOCO_GL:-egl}
# AsyncVectorEnv runs one MuJoCo worker process per env; one OpenMP thread each avoids oversubscription.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

if python -c "import humanoid_bench" 2>/dev/null; then
    echo "HumanoidBench env active (gymnasium $(python -c 'import gymnasium; print(gymnasium.__version__)'))"
else
    echo "Warning: HumanoidBench environment activation may have issues"
fi
