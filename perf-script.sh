#!/bin/bash
# monitor_torch.sh

while true; do
    # Look for the process matching "python train.py" and take the first match.
    pid=$(pgrep -f "python train.py" | head -n 1)

    if [[ -n "$pid" ]]; then
        echo "Found runqueries.sh process with PID: $pid. Attaching perf stat..."
        # Attach perf stat to the process, measuring cycles.
        sudo perf stat -e cycles,instructions,task-clock -p "$pid" -o perf_vgg19.txt
        # Exit the loop after perf completes.
        break
    fi

    # Wait for 100 milliseconds before checking again.
    sleep 0.1
done
