#!/bin/bash
if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
elif [ -n "${ZSH_VERSION}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd )
fi

CONDA_ENV_NAME=${CONDA_ENV_NAME:-hsmaniskill}
source "${SCRIPT_DIR}/source_common.sh"
source "${CONDA_ROOT}/bin/activate" "$CONDA_ENV_NAME"
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:${CONDA_ROOT}/envs/$CONDA_ENV_NAME/lib
# Tasks with downloadable assets (YCB objects, Unitree G1, ...) otherwise stop at an interactive y/n prompt.
export MS_SKIP_ASSET_DOWNLOAD_PROMPT=${MS_SKIP_ASSET_DOWNLOAD_PROMPT:-1}
# Without the NVIDIA Vulkan driver (libnvidia-gl), train with --env.render-backend cpu (software Vulkan).

if python -c "import mani_skill" 2>/dev/null; then
    echo "ManiSkill env active (mani_skill $(python -c 'import mani_skill; print(mani_skill.__version__)'))"
else
    echo "Warning: ManiSkill environment activation may have issues"
fi
