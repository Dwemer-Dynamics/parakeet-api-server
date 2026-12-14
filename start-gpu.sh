#!/bin/bash

set -euo pipefail

cd /home/dwemer/parakeet-api-server/
if [ -s log.txt ]; then
    cp -- log.txt log.previous.txt
fi
: > log.txt
# Load the checksum-verified checkpoint that ddistro_component downloaded, instead of the HF cache.
if [ -f models/parakeet-tdt-0.6b-v3.nemo ]; then
    export PARAKEET_NEMO_MODEL_PATH=/home/dwemer/parakeet-api-server/models/parakeet-tdt-0.6b-v3.nemo
fi
nohup /home/dwemer/parakeet-api-server/start_native.sh >>log.txt 2>&1 </dev/null &
