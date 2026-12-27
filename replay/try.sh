#!/usr/bin/env bash
set -euo pipefail
url=http://127.0.0.1:18386/
remote=(ssh -o BatchMode=yes -o ConnectTimeout=8)
if curl -fsS --noproxy '*' --max-time 2 "${url}info" 2>/dev/null | grep -q '"arm":'; then
    echo "$url"
    exit 0
fi
if lsof -n -iTCP:18386 -sTCP:LISTEN >/dev/null; then
    echo "Порт 18386 уже занят на Mac" >&2
    exit 1
fi
if [[ $# == 0 ]]; then
    result=$("${remote[@]}" homelab 'cd ~/Projects/homelab/ai/qengine &&
        test -r state/sm86_low_level/build/v40.so &&
        ~/.local/bin/gpuq submit --class normal --project sm86_low_level --name sm86-chat --cards 1 --max 3h --hold 0 -- \
        "cd state/sm86_low_level && QE_LIB=build/v40.so FLASH_KV_ARCHIVE_GB=6 ./replay/run.sh demo --context 262144 --idle 3600"')
    job=${result%% *}
else
    job=$1
fi
[[ "$job" =~ ^[a-f0-9]{12}$ ]] || exit 2
echo "Задание на Home Lab $job. Остановить можно командой"
echo "ssh homelab ~/.local/bin/gpuq cancel $job"
"${remote[@]}" -S none -fn -o LogLevel=ERROR -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 \
    -L 127.0.0.1:18386:127.0.0.1:18386 homelab "~/.local/bin/gpuq wait $job --quiet >/dev/null"
until curl -fsS --noproxy '*' --max-time 2 "${url}info" 2>/dev/null | grep -q '"arm":'; do
    rc=0
    "${remote[@]}" homelab "~/.local/bin/gpuq wait $job --timeout 4 --quiet >/dev/null" || rc=$?
    if [[ $rc != 4 ]]; then
        "${remote[@]}" homelab "~/.local/bin/gpuq show $job | head -1"
        exit 1
    fi
done
echo "Чат доступен по адресу $url"
