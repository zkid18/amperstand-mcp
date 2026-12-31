#!/usr/bin/env bash
# install-remote.sh: put a read-only Claude connector for the vault online.
#
#   sudo bash deploy/install-remote.sh vault.example.com
#
# Run it on the vault's server, from a checkout or an unpacked copy of amperstand-mcp. First point
# an A record for that name at the server. Re-running is safe: it updates the code and keeps the
# password. It doesn't touch the vault, its data or its API key, and the vault's current address
# keeps working.
#
# What it does:
#   1. Checks the vault, Caddy and the DNS record. Nothing changes if one of them isn't right.
#   2. Installs the connector in its own folder, /opt/amperstand-mcp, with its own system user.
#   3. Makes a connector password and a signing secret in /etc/amperstand-mcp/env (root only).
#   4. Starts the amperstand-mcp service on 127.0.0.1:8766.
#   5. Adds an HTTPS site for the name to Caddy, after a backup, and checks it from outside in.

set -euo pipefail

HOST="${1:-}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX=/opt/amperstand-mcp
CONF=/etc/amperstand-mcp
SERVICE=amperstand-mcp
CADDYFILE=/etc/caddy/Caddyfile
SITE=/etc/caddy/amperstand-mcp.caddy

say() { echo "==> $*"; }
die() { echo "error: $*" >&2; exit 1; }

# ── 1. checks ──────────────────────────────────────────────────────

[ "$(id -u)" -eq 0 ] || die "run this as root: sudo bash $0 vault.example.com"
[[ "$HOST" =~ ^[a-z0-9-]+(\.[a-z0-9-]+)+$ && ! "$HOST" =~ ^[0-9.]+$ ]] ||
    die "give the connector's name in lower case, without https://. Example: sudo bash $0 vault.example.com"
command -v caddy >/dev/null || die "Caddy isn't installed here. Is this the vault's server?"
[ -f "$CADDYFILE" ] || die "$CADDYFILE not found. This script is for the systemd install, not Docker."

VAULT_ENV=""
for f in /etc/amperstand/env /etc/ampersand/env; do
    if [ -f "$f" ]; then VAULT_ENV="$f"; break; fi
done
[ -n "$VAULT_ENV" ] || die "the vault's settings file (/etc/amperstand/env) isn't here. Is this the vault's server?"
grep -qE '^AMPERS(T)?AND_API_KEY=.' "$VAULT_ENV" || die "no API key in $VAULT_ENV"

curl -fsS -m 10 -o /dev/null http://127.0.0.1:8765/health ||
    die "the vault doesn't answer on 127.0.0.1:8765. Check: systemctl status amperstand-server"

if grep -qF "$HOST" "$CADDYFILE"; then
    die "$CADDYFILE already has $HOST. Add the @connector block from deploy/amperstand-mcp.caddy to it by hand."
fi

SERVER_IP="$(curl -fsS -m 5 http://169.254.169.254/metadata/v1/interfaces/public/0/ipv4/address 2>/dev/null ||
    curl -fsS -m 10 https://ipv4.icanhazip.com || true)"
DNS_IPS="$(getent ahostsv4 "$HOST" | awk '{print $1}' | sort -u | paste -sd' ' || true)"
[ -n "$SERVER_IP" ] || die "couldn't find out this server's public address"
[ "$DNS_IPS" = "$SERVER_IP" ] ||
    die "$HOST points to '${DNS_IPS:-nothing yet}', not to this server ($SERVER_IP). Add an A record for it, wait a few minutes and run this again."

# ── 2. code ────────────────────────────────────────────────────────

say "Installing the connector in $PREFIX"
id -u "$SERVICE" >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin "$SERVICE"
install -d -m 0755 "$PREFIX"
[ -d "$PREFIX/venv" ] || python3 -m venv "$PREFIX/venv"
"$PREFIX/venv/bin/pip" install --quiet --upgrade pip
"$PREFIX/venv/bin/pip" install --quiet --upgrade --force-reinstall --no-deps "$SRC"
"$PREFIX/venv/bin/pip" install --quiet "$SRC"

# ── 3. settings ────────────────────────────────────────────────────

install -d -m 0700 "$CONF"
NEW_PASSWORD=""
if [ ! -f "$CONF/env" ]; then
    say "Making the connector password"
    NEW_PASSWORD="$(openssl rand -hex 16)"
    (
        umask 077
        cat > "$CONF/env" <<EOF
AMPERSTAND_URL=http://127.0.0.1:8765
AMPERSTAND_MCP_PUBLIC_URL=https://$HOST
AMPERSTAND_MCP_PASSWORD=$NEW_PASSWORD
AMPERSTAND_MCP_TOKEN_SECRET=$(openssl rand -hex 32)
AMPERSTAND_MCP_STATE=/var/lib/amperstand-mcp/grants.db
EOF
    )
else
    say "Keeping the settings in $CONF/env"
    sed -i "s|^AMPERSTAND_MCP_PUBLIC_URL=.*|AMPERSTAND_MCP_PUBLIC_URL=https://$HOST|" "$CONF/env"
fi

# ── 4. service ─────────────────────────────────────────────────────

say "Starting the $SERVICE service"
sed "s|@VAULT_ENV@|$VAULT_ENV|" "$SRC/deploy/amperstand-mcp.service" > "/etc/systemd/system/$SERVICE.service"
systemctl daemon-reload
systemctl enable --quiet "$SERVICE"
systemctl restart "$SERVICE"
for i in $(seq 1 30); do
    curl -fsS -m 2 -o /dev/null http://127.0.0.1:8766/mcp/health 2>/dev/null && break
    [ "$i" -lt 30 ] || die "the connector didn't start. See: journalctl -u $SERVICE -n 30"
    sleep 1
done

# ── 5. HTTPS ───────────────────────────────────────────────────────

say "Adding https://$HOST to Caddy"
BACKUP="$CADDYFILE.before-amperstand-mcp"
[ -f "$BACKUP" ] || cp -p "$CADDYFILE" "$BACKUP"
PREVIOUS="$(mktemp)"
cat "$CADDYFILE" > "$PREVIOUS"
sed "s|@HOST@|$HOST|" "$SRC/deploy/amperstand-mcp.caddy" > "$SITE"
chmod 0644 "$SITE"
grep -qxF "import $SITE" "$CADDYFILE" || printf '\nimport %s\n' "$SITE" >> "$CADDYFILE"
if ! CHECK="$(caddy validate --config "$CADDYFILE" --adapter caddyfile 2>&1)"; then
    cat "$PREVIOUS" > "$CADDYFILE"
    echo "$CHECK" | tail -5 >&2
    die "Caddy didn't accept the new site, so it was taken out again. The vault runs as before."
fi
if command -v ufw >/dev/null && [[ "$(ufw status)" == *"Status: active"* ]]; then
    ufw allow 80/tcp >/dev/null
    ufw allow 443/tcp >/dev/null
fi
rm -f "$PREVIOUS"
systemctl reload caddy

say "Waiting for the certificate (up to two minutes)"
for i in $(seq 1 60); do
    CODE="$(curl -sS -m 5 -o /dev/null -w '%{http_code}' -X POST "https://$HOST/mcp" 2>/dev/null || true)"
    [ "$CODE" != "401" ] || break
    [ "$i" -lt 60 ] || die "https://$HOST/mcp doesn't answer yet. Is port 443 open in DigitalOcean's firewall? See: journalctl -u caddy -n 30"
    sleep 2
done

echo
echo "Done. The connector is online and asks for a sign-in."
echo
echo "  Address for Claude:   https://$HOST/mcp"
if [ -z "$NEW_PASSWORD" ]; then
    echo "  Connector password:   unchanged"
elif [ -t 1 ]; then
    echo "  Connector password:   $NEW_PASSWORD"
    echo "                        Save it in your password manager. Claude's sign-in page asks for it."
else
    echo "  Connector password:   sudo grep PASSWORD $CONF/env"
fi
echo
