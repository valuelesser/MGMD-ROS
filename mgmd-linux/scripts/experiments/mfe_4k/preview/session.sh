# Source this helper from a replay launcher with an isolated runtime directory.
preview_setup() {
    local directory=$1
    export DISPLAY="${DISPLAY:-127.0.0.1:47}" QT_X11_NO_MITSHM=1
    xdpyinfo >/dev/null
    local binary
    for binary in encode.so viewer.so; do
        test -s "$directory/$binary" || {
            echo "Build $directory/$binary with build_native.sh" >&2
            return 1
        }
    done
    export PYTHONPATH="$directory:${PYTHONPATH:-}"
}

preview_start() {
    local directory=$1 runtime=$2 stem=$3 video=$4 leading=${5:-0} width height metadata
    fifo_dir=$(mktemp -d "$runtime/.preview.XXXXXX")
    export MGMD_NVENC_PREVIEW_FIFO="$fifo_dir/preview.fifo" MGMD_NVENC_PREVIEW_TIMINGS="$stem-encode.json"
    export MGMD_PREVIEW_PTS="$fifo_dir/pts.json"
    metadata=$(python3 "$directory/source_timing.py" "$video" "$leading" "$MGMD_PREVIEW_PTS")
    read -r width height MGMD_REPLAY_RATE <<< "$metadata"
    export MGMD_REPLAY_RATE
    echo "Preview: ${width}x${height}, source PTS, average $MGMD_REPLAY_RATE fps"
    mkfifo "$MGMD_NVENC_PREVIEW_FIFO"
    /usr/bin/python3 "$directory/viewer.py" "$MGMD_NVENC_PREVIEW_FIFO" "$stem-viewer.json" auto-close "$width" "$height" \
        > "$stem-viewer.log" 2>&1 &
    viewer=$!
    # Do not let the encoder block opening a FIFO without a working reader.
    local attempt
    for attempt in {1..200}; do
        if [[ -e $MGMD_NVENC_PREVIEW_FIFO.ready ]]; then return 0; fi
        if ! kill -0 "$viewer" 2>/dev/null; then break; fi
        sleep .05
    done
    echo "NVDEC viewer startup failed" >&2
    cat "$stem-viewer.log" >&2
    return 1
}

preview_finish() {
    local attempt
    for attempt in {1..40}; do
        if ! kill -0 "$viewer" 2>/dev/null; then break; fi
        sleep .25
    done
    if kill -0 "$viewer" 2>/dev/null; then
        echo "Qt viewer did not finish after the NVENC stream closed" >&2
        return 1
    fi
    local status=0
    wait "$viewer" || status=$?
    viewer=
    preview_cleanup
    return "$status"
}

preview_cleanup() {
    if [[ -n ${viewer:-} ]]; then
        kill -TERM "$viewer" 2>/dev/null || true
        local attempt
        for attempt in {1..10}; do
            if ! kill -0 "$viewer" 2>/dev/null; then break; fi
            sleep .1
        done
        kill -KILL "$viewer" 2>/dev/null || true
        wait "$viewer" 2>/dev/null || true
        viewer=
    fi
    if [[ -n ${fifo_dir:-} ]]; then
        rm -f -- "$fifo_dir/preview.fifo" "$fifo_dir/preview.fifo.ready" "$fifo_dir/pts.json"
        rmdir -- "$fifo_dir"
        fifo_dir=
    fi
    unset MGMD_PREVIEW_PTS MGMD_NVENC_PREVIEW_FIFO MGMD_NVENC_PREVIEW_TIMINGS
}
