#!/usr/bin/env bash
# Download the PhysioNet/CinC Challenge 2019 training data (open access,
# 40,336 ICU stays, ~42 MB) into data/raw/.
#
# Source:  https://physionet.org/content/challenge-2019/1.0.0/
# Licence: Creative Commons Attribution 4.0 (see README for citations).
# Needs wget (macOS: brew install wget).
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/raw

wget -r -N -c -np -nH -nd -A "*.psv" -e robots=off -P data/raw \
  https://physionet.org/files/challenge-2019/1.0.0/training/

echo "Done: $(find data/raw -name '*.psv' | wc -l | tr -d ' ') patient files in data/raw/"
