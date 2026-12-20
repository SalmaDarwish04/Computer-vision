#!/usr/bin/env bash
# vehicle_counter takes ~1.5 min (3000 frames through MOG2)
set -e
python -m parking_occupancy.evaluate
python -m vehicle_counter.evaluate
