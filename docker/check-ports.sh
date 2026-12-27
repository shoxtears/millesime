#!/bin/sh
# Stop `make demo` before anything is built when a port it would publish is taken.
#   check-ports.sh PROJECT
project="$1"

check() {
    service="$1" inside="$2" variable="$3" port="$4"
    # A demo that is already up holds its own ports.
    published=$(docker compose -p "$project" --profile demo port "$service" "$inside" 2>/dev/null)
    [ "${published##*:}" = "$port" ] && return
    # Whatever answers on the port would keep Docker from publishing it.
    if bash -c "exec 3<>/dev/tcp/127.0.0.1/$port" 2>/dev/null; then
        echo "Port $port is taken: set $variable to a free one, as in 'make demo $variable=$((port + 1000))'." >&2
        exit 1
    fi
}

check db 5432 MILLESIME_DB_PORT "${MILLESIME_DB_PORT:-5441}"
check api 8100 MILLESIME_API_PORT "${MILLESIME_API_PORT:-8100}"
check web 3100 MILLESIME_WEB_PORT "${MILLESIME_WEB_PORT:-3100}"
