# Activate the JAX environment (ENNO, FNO, APEBench). Use: source env_jax.sh
# Set ENNO_JAX_VENV if the virtual environment is not .venv-jax in this folder.
source "${ENNO_JAX_VENV:-.venv-jax}/bin/activate"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
