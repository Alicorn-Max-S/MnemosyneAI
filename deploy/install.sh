#!/usr/bin/env bash
# Install or update the Mnemosyne web app on an Ubuntu server. Safe to re-run:
# it keeps the access token, the API key, and all memories.
#
#   curl -fsSL <raw url of this file> | bash -s -- <hostname that points here>
set -euo pipefail

SITE="${1:-}"
REPO="${MNEMOSYNE_REPO:-https://github.com/Alicorn-Max-S/MnemosyneAI.git}"
BRANCH="${MNEMOSYNE_BRANCH:-claude/ecstatic-darwin-zvfxtw}"
DIR=/opt/mnemosyne-web
ENV_FILE="$DIR/deploy/.env"
LOG=/var/log/mnemosyne-web-build.log

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }
compose() { docker compose --project-directory "$DIR/deploy" -f "$DIR/deploy/compose.yaml" --env-file "$ENV_FILE" "$@"; }

main() {
  [ "$(id -u)" = 0 ] || die "run this as root."
  [[ "$SITE" =~ ^[A-Za-z0-9.-]*$ ]] || die "'$SITE' is not a hostname."

  local packages=()
  command -v git >/dev/null || packages+=(git)
  command -v curl >/dev/null || packages+=(curl)
  if ! command -v docker >/dev/null; then
    packages+=(docker.io docker-compose-v2)
  elif ! docker compose version >/dev/null 2>&1; then
    die "Docker is here but its compose plugin is not. Install that plugin, then re-run."
  fi
  if [ ${#packages[@]} -gt 0 ]; then
    say "Installing ${packages[*]}"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${packages[@]}"
  fi

  say "Getting the code into $DIR"
  if [ -d "$DIR/.git" ]; then
    [ -z "$(git -C "$DIR" status --porcelain --untracked-files=no)" ] \
      || die "$DIR has local edits; commit or undo them first."
    git -C "$DIR" fetch -q --depth 1 "$REPO" "$BRANCH"
    git -C "$DIR" checkout -q --detach FETCH_HEAD
  elif [ -e "$DIR" ]; then
    die "$DIR exists but isn't this project."
  else
    git clone -q --depth 1 --branch "$BRANCH" "$REPO" "$DIR"
  fi

  if [ ! -f "$ENV_FILE" ]; then
    local key=""
    if { exec 3</dev/tty; } 2>/dev/null; then
      printf '\nOptional: paste a NousResearch API key so an LLM can split messages into facts.\nIt stays hidden. Or just press Enter to skip: '
      read -rs key <&3 || true
      exec 3<&-
      echo
    fi
    (umask 077; printf 'MNEMOSYNE_TOKEN=%s\nNOUSRESEARCH_API_KEY=%s\n' \
      "$(od -An -tx1 -N24 /dev/urandom | tr -d ' \n')" "$key" > "$ENV_FILE")
  fi
  local token
  token=$(sed -n 's/^MNEMOSYNE_TOKEN=//p' "$ENV_FILE")

  # Detached, so a phone that locks mid-build doesn't kill it. Re-running waits here.
  say "Building (the first time takes several minutes; log: $LOG)"
  export SITE
  setsid -w flock "$DIR/.git/build.lock" docker compose --project-directory "$DIR/deploy" \
    -f "$DIR/deploy/compose.yaml" --env-file "$ENV_FILE" build --progress plain app \
    >"$LOG" 2>&1 </dev/null &
  local build=$!
  while kill -0 $build 2>/dev/null; do printf .; sleep 5; done
  wait $build || { tail -n 25 "$LOG"; die "the build failed; the full log is $LOG"; }

  say "Starting"
  compose up -d app
  local state=""
  for _ in $(seq 60); do
    state=$(docker inspect -f '{{.State.Health.Status}}' "$(compose ps -q app)")
    [ "$state" = healthy ] && break
    printf .; sleep 5
  done
  [ "$state" = healthy ] || { compose logs --tail 40 app; die "the app didn't come up."; }

  local url=""
  start_https || start_tunnel || die "the app runs, but no public address could be set up."

  printf '\n\nMnemosyne is running. Open this on your phone:\n\n  %s/#token=%s\n\n' "$url" "$token"
  printf 'The link holds your password, so keep it private. Running this installer again updates the app and prints the link again.\n'
}

# HTTPS on the server's own name. Fails if another program holds 80 or 443, or no certificate comes.
start_https() {
  [ -n "$SITE" ] || return 1
  if [ -z "$(compose --profile https ps -q caddy)" ] \
    && [ -n "$(ss -ltnH '( sport = :80 or sport = :443 )')" ]; then
    say "Another program already uses port 80 or 443, so leaving those alone"
    return 1
  fi
  say "Setting up https://$SITE"
  if compose --profile https up -d caddy; then
    for _ in $(seq 30); do
      if curl -fsS -m 5 "https://$SITE/healthz" >/dev/null 2>&1; then
        compose --profile tunnel rm -sf tunnel >/dev/null 2>&1 || true
        url="https://$SITE"
        return 0
      fi
      printf .; sleep 3
    done
  fi
  compose logs --tail 5 caddy || true
  compose --profile https rm -sf caddy >/dev/null 2>&1 || true
  return 1
}

# A Cloudflare quick tunnel: needs no open port, but the address changes when it restarts.
start_tunnel() {
  say "Using a temporary Cloudflare address instead"
  compose --profile tunnel up -d tunnel || return 1
  for _ in $(seq 20); do
    url=$(compose --profile tunnel logs --no-log-prefix tunnel 2>&1 \
      | grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' | tail -n 1 || true)
    if [ -n "$url" ] && curl -fsS -m 5 "$url/healthz" >/dev/null 2>&1; then
      echo "This address changes if the server restarts; re-run the installer for the new one."
      return 0
    fi
    printf .; sleep 3
  done
  [ -n "$url" ]
}

main
