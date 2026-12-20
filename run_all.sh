#!/usr/bin/env bash
set -e
python -m panorama_stitcher.evaluate
python -m fruit_sizer.calibrate --demo
python -m fruit_sizer.evaluate 30
python -m isp_demo.evaluate
