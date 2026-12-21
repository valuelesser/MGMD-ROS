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
    local directory=$1 runtime=$2 stem=$3 width=$4 height=$5
    fifo_dir=$(mktemp -d "$runtime/.preview.XXXXXX")
    export MGMD_NVENC_PREVIEW_FIFO="$fifo_dir/preview.fifo" MGMD_NVENC_PREVIEW_TIMINGS="$stem-encode.json"
    mkfifo "$MGMD_NVENC_PREVIEW_FIFO"
    /usr/bin/python3 "$directory/viewer.py" "$MGMD_NVENC_PREVIEW_FIFO" "$stem-viewer.json" auto-close "$width" "$height" \
        > "$stem-viewer.log" 2>&1 &
    viewer=$!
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
        rm -f -- "$fifo_dir/preview.fifo"
        rmdir -- "$fifo_dir"
        fifo_dir=
    fi
    unset MGMD_NVENC_PREVIEW_FIFO MGMD_NVENC_PREVIEW_TIMINGS
}
