#!/usr/bin/env bash
# Regenerates synthetic data, runs every evaluation, and rewrites results/ (about 1 minute).
set -e
python -m doc_scanner.evaluate 40
python -m lane_detector.evaluate
python -m coin_counter.evaluate 40
