#!/bin/bash
set -uex

apt update
apt install -y git curl wget gcc make openssl libssl-dev libbz2-dev libreadline-dev libsqlite3-dev libffi-dev zlib1g-dev liblzma-dev

git clone https://github.com/pyenv/pyenv.git /opt/pyenv
export PYENV_ROOT=/opt/pyenv
export PATH="${PYENV_ROOT}/shims:${PYENV_ROOT}/bin:${PATH}"

# Install Python.
python_version=${python_version:-3.11.14}
echo "python ${python_version}"
pyenv install ${python_version}
pyenv global ${python_version}
eval "$(pyenv init --path)"

# Use CUDA 12 wheels for the GPU runners, including the minimum torch version.
python -m pip install pytest pytest-cov scipy
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.13.0
python -m pip install .
python -m pytest -m gpu pfhedge .

python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1
python -m pytest -m gpu --cov-report=html --cov pfhedge .

mv htmlcov /output/htmlcov
