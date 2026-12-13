#!/usr/bin/env bash
# Always-on Priya: sets up the phone server on a fresh Ubuntu cloud machine
# (made for Oracle Cloud's Always Free ARM VM, Ubuntu 24.04).
#
# On the VM:
#     curl -fsSLO https://raw.githubusercontent.com/aryayas/voice-receptionist/main/deploy/setup_server.sh
#     bash setup_server.sh
#
# Safe to run again: it pulls the latest code and restarts Priya, keeping your .env.
# Optional: HOST=my-name.duckdns.org bash setup_server.sh   (use your own hostname)
#
# What you get:
#   https://<host>/            the browser dialer (PIN protected)
#   https://<host>/twilio/voice  the webhook for a Twilio number
#   Priya restarts by herself after a crash or a reboot (systemd).

set -euo pipefail

REPO_URL="https://github.com/aryayas/voice-receptionist.git"
APP_DIR="$HOME/voice-receptionist"
PORT=8000
SERVICE=priya

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }
fail() { printf '\n\033[1;31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

[ "$(id -u)" -ne 0 ] || fail "Run this as your normal user (ubuntu), not with sudo."
command -v sudo >/dev/null || fail "sudo is missing."

# ------------------------------------------------------------------ 1. packages
step "1/7  Installing system packages"
echo iptables-persistent iptables-persistent/autosave_v4 boolean true | sudo debconf-set-selections
echo iptables-persistent iptables-persistent/autosave_v6 boolean true | sudo debconf-set-selections
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
    git curl python3 python3-venv python3-pip caddy iptables-persistent

# ------------------------------------------------------------------ 2. code
step "2/7  Getting the code"
if [ -d "$APP_DIR/.git" ]; then
    git -C "$APP_DIR" pull --ff-only
else
    git clone "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

# ------------------------------------------------------------------ 3. python
step "3/7  Installing Python packages (a few minutes the first time)"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -r requirements.txt

# ------------------------------------------------------------------ 4. address
step "4/7  Working out this server's public address"
if [ -z "${HOST:-}" ]; then
    IP="$(curl -fsS https://api.ipify.org || curl -fsS https://ifconfig.me)"
    [[ "$IP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "Could not find the public IP (got '$IP')."
    HOST="${IP//./-}.sslip.io"   # free DNS name that points to this IP
fi
PUBLIC_URL="https://$HOST"
echo "    Public address: $PUBLIC_URL"

# ------------------------------------------------------------------ 5. secrets
step "5/7  Settings (.env)"
set_env() {  # set_env KEY VALUE: replace the line if it exists, else add it
    K="$1" V="$2" awk 'BEGIN { k = ENVIRON["K"]; v = ENVIRON["V"] }
        index($0, k "=") == 1 { print k "=" v; done = 1; next } { print }
        END { if (!done) print k "=" v }' .env > .env.tmp
    mv .env.tmp .env
    chmod 600 .env
}
if [ ! -f .env ]; then
    cp .env.example .env
    chmod 600 .env
    read -rsp "    Paste your GEMINI_API_KEY (hidden): " key; echo
    [ -n "$key" ] || fail "A Gemini key is required."
    set_env GEMINI_API_KEY "$key"
    read -rp  "    Choose a 4-6 digit PHONE_PIN for the browser dialer: " pin
    [[ "$pin" =~ ^[0-9]{4,6}$ ]] || fail "The PIN must be 4-6 digits."
    set_env PHONE_PIN "$pin"
    read -rsp "    Paste your TWILIO_AUTH_TOKEN (hidden; press Enter to add it later): " tok; echo
    set_env TWILIO_AUTH_TOKEN "$tok"
    set_env WHISPER_MODEL small
    set_env MAX_CALLS 2
else
    echo "    Keeping your existing .env"
fi
set_env PUBLIC_URL "$PUBLIC_URL"
grep -q "^GEMINI_API_KEY=..*" .env || fail "GEMINI_API_KEY is empty in $APP_DIR/.env"
grep -q "^PHONE_PIN=..*" .env || fail "PHONE_PIN is empty in $APP_DIR/.env (a public server needs one)"

step "     Downloading the Whisper model once (so calls don't wait for it)"
.venv/bin/python -c "from voice import stt; stt.get_engine('whisper').model; print('    Whisper ready')"

# ------------------------------------------------------------------ 6. services
step "6/7  Starting Priya as a service, with HTTPS in front"
sudo tee /etc/systemd/system/$SERVICE.service >/dev/null <<EOF
[Unit]
Description=Priya - AI voice receptionist (phone server)
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/python serve.py --host 127.0.0.1 --port $PORT
Restart=always
RestartSec=5
Environment=PYTHONUNBUFFERED=1
Environment=PYTHONUTF8=1

[Install]
WantedBy=multi-user.target
EOF

# Caddy gets a free HTTPS certificate for HOST and forwards everything
# (including the call's WebSocket) to Priya on localhost.
sudo tee /etc/caddy/Caddyfile >/dev/null <<EOF
$HOST {
    reverse_proxy 127.0.0.1:$PORT
}
EOF

# Oracle's Ubuntu images block every port except SSH, so open 80 (certificate check) and 443
for p in 80 443; do
    sudo iptables -C INPUT -p tcp --dport $p -m state --state NEW -j ACCEPT 2>/dev/null \
        || sudo iptables -I INPUT 1 -p tcp --dport $p -m state --state NEW -j ACCEPT
done
sudo netfilter-persistent save >/dev/null

sudo systemctl daemon-reload
sudo systemctl enable --now $SERVICE >/dev/null 2>&1
sudo systemctl restart $SERVICE
sudo systemctl enable caddy >/dev/null 2>&1
sudo systemctl restart caddy

# ------------------------------------------------------------------ 7. check
step "7/7  Checking it works from the internet (up to 2 minutes)"
for _ in $(seq 1 24); do
    if curl -fsS --max-time 5 "$PUBLIC_URL/health" 2>/dev/null; then
        printf '\n\n\033[1;32mPriya is live: %s\033[0m\n' "$PUBLIC_URL"
        echo "  Twilio webhook (A call comes in, HTTP POST): $PUBLIC_URL/twilio/voice"
        echo "  Live logs:   journalctl -u $SERVICE -f"
        echo "  Update:      bash setup_server.sh"
        exit 0
    fi
    sleep 5
done

echo
echo "Not reachable yet. Look at these, then tell Claude what they say:"
echo "  sudo systemctl status $SERVICE --no-pager | tail -20"
echo "  sudo journalctl -u caddy --no-pager | tail -20"
echo "Most common cause: ports 80/443 not open in Oracle's Security List (see deploy/README)."
exit 1
