# Common switches for both native replay entry points. Keep unmodified log names
# for full detection and separate partial-model runs from the scoring baseline.
replay_options() {
    export MGMD_ENABLE_LAC=true MGMD_ENABLE_LAD=true
    preview_enabled=1
    replay_suffix=
    replay_clips=()
    local arg
    for arg in "$@"; do
        case "$arg" in
            --no-lac) MGMD_ENABLE_LAC=false ;;
            --no-lad) MGMD_ENABLE_LAD=false ;;
            --no-preview) preview_enabled=0 ;;
            -*) echo "Unknown replay option: $arg" >&2; return 2 ;;
            *) replay_clips+=("$arg") ;;
        esac
    done
    if [[ $MGMD_ENABLE_LAC == false ]]; then replay_suffix+="-no-lac"; fi
    if [[ $MGMD_ENABLE_LAD == false ]]; then replay_suffix+="-no-lad"; fi
    if (( ! preview_enabled )); then replay_suffix+="-headless"; fi
    echo "LAC=$MGMD_ENABLE_LAC LAD=$MGMD_ENABLE_LAD preview=$preview_enabled"
}
