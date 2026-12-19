#!/bin/bash
# gates.sh (MTP preset as shipped: mix and every served gate), then mix_plain.sh (no draft), then production.
cd "$(dirname "$0")"
bash gates.sh
bash mix_plain.sh
echo "AFTER-DONE $(date +%H:%M)"
