#!/usr/bin/env bash
# Sourced by the setup_*.sh and source_*_setup.sh scripts after they set SCRIPT_DIR.

HEF_ROOT=$(dirname "$SCRIPT_DIR")
HOLOSOMA_ROOT=$HEF_ROOT/thirdparty/holosoma
HOLOSOMA_DIR=$HOLOSOMA_ROOT/src/holosoma
TORCH_VERSION=2.7.1

# holosoma's workspace (as in its scripts/source_common.sh): the suite envs live next to holosoma's own.
HOLOSOMA_DEPS_DIR=${HOLOSOMA_DEPS_DIR:-$HOME/.holosoma_deps}
WORKSPACE_DIR=$HOLOSOMA_DEPS_DIR
CONDA_ROOT=$HOLOSOMA_DEPS_DIR/miniconda3

hef_ensure_holosoma() {
  [[ -f $HOLOSOMA_ROOT/scripts/source_common.sh ]] || git -C "$HEF_ROOT" submodule update --init thirdparty/holosoma
}

hef_ensure_conda() {
  if [[ $(uname -s) != Linux ]]; then
    echo "Unsupported OS: the benchmark suites need Linux + CUDA."; exit 1
  fi
  mkdir -p "$WORKSPACE_DIR"
  if [[ ! -x $CONDA_ROOT/bin/conda ]]; then
    mkdir -p "$CONDA_ROOT"
    curl -fL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o "$CONDA_ROOT/miniconda.sh"
    bash "$CONDA_ROOT/miniconda.sh" -b -u -p "$CONDA_ROOT"
    rm "$CONDA_ROOT/miniconda.sh"
  fi
  "$CONDA_ROOT/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
  "$CONDA_ROOT/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
}

# Usage: hef_activate_env <python version> [conda-forge packages...]; creates $CONDA_ENV_NAME if missing.
hef_activate_env() {
  local python_version=$1 env_root=$CONDA_ROOT/envs/$CONDA_ENV_NAME actual
  shift
  if [[ ! -d $env_root ]]; then
    # libmamba instead of installing mamba into base, which pulls conda-forge's conda and breaks the ToS plugin.
    "$CONDA_ROOT/bin/conda" create -y --solver libmamba -n "$CONDA_ENV_NAME" "python=$python_version" \
      -c conda-forge --override-channels
  fi
  actual=$("$env_root/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
  if [[ $actual != "$python_version" ]]; then
    echo "$CONDA_ENV_NAME requires Python $python_version but has $actual; remove $env_root and rerun."; exit 1
  fi
  if (( $# )); then
    "$CONDA_ROOT/bin/conda" install -y -n "$CONDA_ENV_NAME" -c conda-forge --override-channels "$@"
  fi
  source "$CONDA_ROOT/bin/activate" "$CONDA_ENV_NAME"
}

# Torch goes first and only once: holosoma leaves it unpinned (via tensordict), so pip would pick PyPI's
# newest (CUDA 13) build; pip_constraints.txt (PIP_CONSTRAINT) then keeps every later install on it.
hef_install_holosoma() {
  python -m pip install --upgrade pip
  pip install "torch==$TORCH_VERSION" --index-url https://download.pytorch.org/whl/cu128
  pip install -e "$HOLOSOMA_DIR"
}

hef_install_extension() {
  pip install -e "$HEF_ROOT"
  # holosoma pins wandb==0.22.0; 0.22.3 is the first `wandb login` that accepts >40-char API keys.
  pip install "wandb==0.22.3"
}

# Usage: hef_checkout <dir> <url> <commit>
hef_checkout() {
  local dir=$1 url=$2 commit=$3
  [[ -d $dir/.git ]] || git clone "$url" "$dir"
  git -C "$dir" cat-file -e "$commit^{commit}" 2>/dev/null || git -C "$dir" fetch origin "$commit"
  git -C "$dir" checkout -q "$commit"
}

hef_check_torch() {
  python -c "import torch, holosoma, hefastsac
assert torch.__version__.startswith('2.7.') and torch.__version__.endswith('+cu128'), torch.__version__
assert torch.cuda.is_available(), 'CUDA not available'
print(f'torch {torch.__version__}, cuda ok')"
}
