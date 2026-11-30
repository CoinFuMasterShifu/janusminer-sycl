#!/bin/sh
set -eu
entry=$(readlink -f -- "$0")
root=$(dirname -- "$entry")
export LD_LIBRARY_PATH="$root/lib:$root/lib/hipSYCL/llvm-to-backend${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The build environment's ICD loader defaults to its own installation prefix.
export OCL_ICD_VENDORS="${OCL_ICD_VENDORS:-/etc/OpenCL/vendors}"
exec "$root/bin/${entry##*/}" "$@"
