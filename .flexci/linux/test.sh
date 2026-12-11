#!/bin/bash
set -uex

apt update
apt install -y git curl wget gcc make openssl libssl-dev libbz2-dev libreadline-dev libsqlite3-dev libffi-dev zlib1g-dev liblzma-dev

git clone https://github.com/pyenv/pyenv.git /opt/pyenv
export PYENV_ROOT=/opt/pyenv
export PATH="${PYENV_ROOT}/shims:${PYENV_ROOT}/bin:${PATH}"

# Install Python.
python_version=${python_version:-3.9.7}
echo "python ${python_version}"
pyenv install ${python_version}
pyenv global ${python_version}
eval "$(pyenv init --path)"

# Let pip select a Poetry version compatible with the test interpreter.
python -m pip install poetry

python -m poetry install

python -m poetry run pip uninstall -y torch
python -m poetry run pip install --no-cache-dir "torch>=2.0.0,<3"

python -m poetry run pytest -m gpu pfhedge .

python -m poetry run pip uninstall -y torch
python -m poetry run pip install --no-cache-dir "torch<2.0.0"

python -m poetry run pytest -m gpu --cov-report=html --cov pfhedge .

mv htmlcov /output/htmlcov
