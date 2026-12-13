# Always-on deployment (Oracle Cloud Always Free + Twilio)

Priya runs 24/7 on a free ARM virtual machine, with HTTPS, and answers a real
Twilio phone number. Only the clinic receptionist (Priya) is deployed: Disha
reads and changes my personal job data, so she stays on my laptop.

```
Caller's phone ──► Twilio number ──► https://<host>/twilio/voice  (signed webhook)
                                     wss://<host>/media           (call audio)
Browser dialer ──► https://<host>/  (PIN)        │
                                                  ▼
                          Caddy (HTTPS, Let's Encrypt) ──► serve.py on 127.0.0.1:8000
                                                            (systemd: restarts by itself)
```

## 1. Create the virtual machine (Oracle Cloud console)

1. **☰ Menu → Compute → Instances → Create instance**, name it `priya`
2. **Image:** *Change image* → **Canonical Ubuntu 24.04**
3. **Shape:** *Change shape* → **Ampere** → `VM.Standard.A1.Flex`, **4 OCPUs, 24 GB**
   (if it says *Out of capacity*, try **2 OCPUs, 12 GB**, or try again later)
4. **Networking:** create a new virtual cloud network with a **public subnet**, and keep
   **Assign a public IPv4 address** on
5. **SSH keys:** *Generate a key pair for me* → **Download private key**
   and save it as `C:\Users\hp\.ssh\priya.key`
6. **Create**, wait until it says *Running*, and copy the **Public IP address**

## 2. Open ports 80 and 443 (Oracle's cloud firewall)

**Instance page → Subnet link → Security → Security list → Add Ingress Rules**, twice:

| Source CIDR | IP Protocol | Destination port |
|---|---|---|
| `0.0.0.0/0` | TCP | `80` |
| `0.0.0.0/0` | TCP | `443` |

(Port 80 is only used by Let's Encrypt to check the server before issuing the certificate.)

## 3. Run the setup script

From Git Bash on the laptop:

```bash
ssh -i ~/.ssh/priya.key ubuntu@<PUBLIC_IP>
```

Then on the server:

```bash
curl -fsSLO https://raw.githubusercontent.com/aryayas/voice-receptionist/main/deploy/setup_server.sh
bash setup_server.sh
```

It asks for the Gemini key, a PIN and (optionally) the Twilio auth token, then prints:

```
Priya is live: https://<ip-with-dashes>.sslip.io
```

## 4. Connect the Twilio number

1. **Twilio console → Phone Numbers → Manage → Active numbers →** click the number
2. **Voice configuration → A call comes in:** Webhook, `https://<host>/twilio/voice`, **HTTP POST** → Save
3. Put the **Auth Token** (console home page, *Account info*) in the server's `.env`:
   ```bash
   nano ~/voice-receptionist/.env        # TWILIO_AUTH_TOKEN=...
   sudo systemctl restart priya
   ```
   With the token set, any webhook that Twilio didn't sign is rejected.
4. Call the number from the phone you verified with Twilio.

## Everyday commands (on the server)

| Command | What it does |
|---|---|
| `journalctl -u priya -f` | Watch calls live |
| `sudo systemctl restart priya` | Restart after editing `.env` |
| `bash setup_server.sh` | Pull the latest code from GitHub and restart |
| `curl https://<host>/health` | Is it up, how many calls are active |

## Limits worth knowing

- **Twilio trial:** only verified numbers can call it, and it's a US number, so calling from India is an international call
- **ARM CPU, no GPU:** Whisper `small` takes a few seconds per reply; `MAX_CALLS=2` keeps calls responsive
- **Idle reclamation:** Oracle stops Always Free instances whose CPU, network and memory use all stay
  below 15% for 7 days, after an email warning. A quiet demo server can match that. A stopped
  instance can be started again from the console (the code and `.env` are kept); upgrading the
  account to Pay As You Go removes the rule, and Always Free resources stay free there
- **If the certificate fails** (`journalctl -u caddy`), get a free name from duckdns.org pointing to the IP and run
  `HOST=yourname.duckdns.org bash setup_server.sh`
