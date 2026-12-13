#!/usr/bin/env bash
# Record whatever is playing through the speakers, in real time, to an MP3.
#
#   ./record_system_audio.sh [output.mp3]
#
# Start it, press play in your browser/player, then press Ctrl+C (or q)
# when the sound has finished. Silence before you pressed play and after
# the sound ended is trimmed automatically, and the volume is raised so the
# loudest moment sits at -6 dB. Change that with e.g. PEAK_DB=-3 ./record...
#
# Why the temporary "recorder" output: the normal speaker output mixes in
# 16-bit. Any app volume below 100% then adds faint rounding noise that is
# only there while sound plays (silence stays clean). Boosting a quiet
# recording makes that noise audible during speech. So while recording, all
# sound is routed through a 32-bit float output (no rounding) that is
# recorded, and passed on to your speakers so you still hear it. Everything
# is put back as it was when the script ends.

set -u

out="${1:-recording-$(date +%Y%m%d-%H%M%S).mp3}"
[[ "$out" == *.mp3 ]] || out="$out.mp3"

speakers="${SINK:-$(pactl get-default-sink)}"
rec_sink="recorder_f32_$$"
raw="$(mktemp --suffix=.wav)"
trimmed="$(mktemp --suffix=.wav)"
null_mod=""; loop_mod=""; keepalive=""; moved=()

restore() {
  [[ -n "$keepalive" ]] && kill "$keepalive" 2>/dev/null
  # Send every stream back to the speakers, restore the default output.
  if [[ -n "$null_mod" ]]; then
    pactl set-default-sink "$speakers" 2>/dev/null
    for id in $(pactl list short sink-inputs | awk -v s="$rec_sink_id" '$2 == s { print $1 }'); do
      pactl move-sink-input "$id" "$speakers" 2>/dev/null
    done
  fi
  [[ -n "$loop_mod" ]] && pactl unload-module "$loop_mod" 2>/dev/null
  [[ -n "$null_mod" ]] && pactl unload-module "$null_mod" 2>/dev/null
  null_mod=""; loop_mod=""; keepalive=""
}
trap 'restore; rm -f "$raw" "$trimmed"' EXIT

# 1. Temporary 32-bit float output, passed on to the speakers.
null_mod="$(pactl load-module module-null-sink sink_name="$rec_sink" \
  format=float32le rate=48000 channels=2 \
  sink_properties=device.description=Recorder)" || { echo "Could not create the recorder output." >&2; exit 1; }
rec_sink_id="$(pactl list short sinks | awk -v n="$rec_sink" '$2 == n { print $1 }')"
loop_mod="$(pactl load-module module-loopback source="$rec_sink.monitor" \
  sink="$speakers" latency_msec=60)" || { echo "Could not connect the recorder to the speakers." >&2; exit 1; }

# 2. Route sound through it: new streams (default) and ones already open.
pactl set-default-sink "$rec_sink"
for id in $(pactl list short sink-inputs | awk '{ print $1 }'); do
  # Don't move our own loopback into itself.
  owner="$(pactl list sink-inputs | awk -v id="$id" '
    $0 ~ "^Sink Input #"id"$" { f = 1; next } /^Sink Input #/ { f = 0 }
    f && /Owner Module:/ { print $3 }')"
  [[ "$owner" == "$loop_mod" ]] && continue
  pactl move-sink-input "$id" "$rec_sink" 2>/dev/null
done

# An idle output goes to sleep and the first fraction of a second of sound is
# lost while it wakes up. Feed it digital silence (adds nothing) meanwhile.
pacat --raw --device="$rec_sink" --rate=48000 --channels=2 --format=float32le \
  --latency-msec=100 /dev/zero 2>/dev/null &
keepalive=$!

echo "Recording (32-bit float) from everything playing on: $speakers"
echo ">>> Press play now. Press Ctrl+C when it has finished. <<<"
echo

# 3. Record in float. Ctrl+C stops parecord, not this script.
trap 'true' INT
parecord --device="$rec_sink.monitor" --format=float32le --rate=48000 \
  --channels=2 --file-format=wav "$raw"
trap - INT

# Put the audio routing back now; the rest is just file processing.
restore

if [[ ! -s "$raw" ]]; then
  echo "Nothing was recorded." >&2
  exit 1
fi

echo
echo "Trimming silence and saving MP3..."
# Remove silence at the start, then reverse, remove silence at the (new)
# start, reverse back: trims both ends without touching pauses in between.
# Kept in 32-bit float: converting a quiet recording to 16-bit here would
# add the same rounding noise again.
ffmpeg -hide_banner -loglevel error -y -i "$raw" \
  -af "silenceremove=start_periods=1:start_threshold=-120dB:start_silence=0.05,areverse,asetpts=N/SR/TB,silenceremove=start_periods=1:start_threshold=-120dB:start_silence=0.05,areverse,asetpts=N/SR/TB" \
  -c:a pcm_f32le "$trimmed"

# Boost the volume so the loudest moment sits at $PEAK_DB (default -6 dB,
# leaving headroom so loud parts don't distort).
peak="$(ffmpeg -hide_banner -i "$trimmed" -af volumedetect -f null - 2>&1 \
  | sed -n 's/.*max_volume: \(-\?[0-9.]*\) dB.*/\1/p')"
gain="$(awk -v p="${peak:-0}" -v t="${PEAK_DB:--6}" 'BEGIN { g = t - p; printf "%.2f", (g > 0 ? g : 0) }')"
[[ "$gain" != "0.00" ]] && echo "Boosting volume by ${gain} dB"

ffmpeg -hide_banner -loglevel error -y -i "$trimmed" -af "volume=${gain}dB" \
  -codec:a libmp3lame -b:a 320k "$out"

dur="$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out" 2>/dev/null)"
if awk -v d="${dur:-0}" 'BEGIN { exit !(d + 0 < 0.1) }'; then
  echo "Saved $out, but it is silent: was anything playing?" >&2
else
  printf "Saved %s (%.1f s)\n" "$out" "$dur"
fi
