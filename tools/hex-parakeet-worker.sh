#!/usr/bin/env bash
# Superwhisper SW_ASR_WORKER shim: run Parakeet TDT 0.6B v3 on Hexagon HTP v73.
#
# Superwhisper spawns this as:  <this> <model_path> <backend>
# We ignore those two args; build/hex-asr-daemon's auto worker mode (positional.size()==2)
# loads HEX_ASR_MODEL if set (live config: q8_0), else HTP_PARAKEET_MODEL, else its
# built-in default models/ggml-parakeet-tdt-0.6b-v3-q4_0.bin.
#
# The HTP runtime needs these three vars set or the DSP graph hangs at execute:
#   DSPQUEUE_QUEUE_MONITOR=2      (queue-monitor pump thread for this CDSP firmware)
#   ADSP_LIBRARY_PATH            (unsigned shell + skel dir)
#   LD_LIBRARY_PATH              (libggml-hexagon / libggml-htp-v73)
set -euo pipefail

HEXLIB=$HOME/Work/tries/llama-snapdragon/llama-b13083/lib
export DSPQUEUE_QUEUE_MONITOR=2
export ADSP_LIBRARY_PATH="$HEXLIB:/usr/lib/dsp/cdsp"
export LD_LIBRARY_PATH="$HEXLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

exec ${HEXRT_ROOT:-$HOME/Work/hexrt}/build/hex-asr-daemon "$@"
