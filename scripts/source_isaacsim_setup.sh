#!/bin/bash
# Activates upstream holosoma's hssim env (which also accepts the Isaac Sim EULA).
if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
elif [ -n "${ZSH_VERSION}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd )
fi
source "$(dirname "$SCRIPT_DIR")/thirdparty/holosoma/scripts/source_isaacsim_setup.sh"
