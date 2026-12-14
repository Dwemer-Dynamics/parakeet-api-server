#!/usr/bin/env bash

set -euo pipefail

cd /home/dwemer/parakeet-api-server

# The pinned numpy and scipy have no Python 3.13 wheels, and Debian 13's python3 is 3.13.
if [ ! -x /usr/local/bin/ddistro_python311 ]; then
    echo "Update DwemerDistro, then install Parakeet again."
    exit 1
fi
PYTHON_CMD="$(/usr/local/bin/ddistro_python311)"
export PYTHON_CMD
if [ -e venv/bin/python ] &&
   [ "$(venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)" != "3.11" ]; then
    echo "Rebuilding the Parakeet environment with Python 3.11."
    rm -rf venv
fi

./install.sh
./conf.sh
