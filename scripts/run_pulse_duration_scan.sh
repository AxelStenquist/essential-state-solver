
#!/usr/bin/env bash

set -e

cd "$(dirname "$0")/.."

# for tau in 4 8 12 16 20 24 28 32 36 40 44; do
for tau in 6 10 14 18 22 26 30 34 38 42; do

    echo
    echo "Running pulse duration ${tau} fs"

    directory="results/article/duration_scan/${tau}fs"

    mkdir -p "$directory"

    ./build-release/helium_demo \
        5.0 8 201 101 "$tau" --pulse-end-only

    cp results/helium_wavefunction_pulse_end_*.csv \
        "$directory/"

done

echo
echo "Pulse-duration scan completed"
