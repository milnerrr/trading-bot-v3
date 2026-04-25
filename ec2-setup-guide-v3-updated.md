# EC2 Setup Guide — Trading Bot V3
> Fresh EC2 instance setup through to live-running bot. Repo path: `~/trading-bot-v3`

---

## Recommended Instance Spec

| Setting | Value |
|---|---|
| **Instance type** | `t3.medium` (2 vCPU, 4GB RAM, ~$30/month) |
| **OS / AMI** | Amazon Linux 2023 |
| **Storage** | 20 GB gp3 SSD |
| **Region** | `us-east-1` (N. Virginia) — closest to Alpaca's servers |
| **Security Group** | Inbound: SSH (port 22) from your IP only |
| **Key pair** | Save `.pem` to `~/.ssh/` on your Mac |

> **Why t3.medium:** FinBERT alone consumes 1.2–1.5GB RAM. The 4GB gives comfortable headroom for FinBERT + CNN pattern model running simultaneously without OOM kills mid-session.

---

## Step 1: SSH Into the Instance (from your Mac)

```bash
chmod 400 ~/.ssh/your-key.pem
ssh -i ~/.ssh/your-key.pem ec2-user@<your-ec2-public-ip>
```

Verify OS:
```bash
cat /etc/os-release
```

---

## Step 2: System Update + Core Tools

```bash
sudo dnf update -y
sudo dnf groupinstall "Development Tools" -y
sudo dnf install -y patch git gcc make zlib-devel bzip2 bzip2-devel \
    readline-devel sqlite sqlite-devel openssl-devel \
    tk-devel libffi-devel xz-devel ncurses-devel \
    gdbm-devel libuuid-devel wget tmux htop
```

> **Note:** The full list above prevents pyenv build failures (missing `patch`, `libffi`, etc.)

---

## Step 3: Install Python 3.11

### Option A — Native (Fastest, Recommended)
```bash
sudo dnf install -y python3.11 python3.11-pip python3.11-devel
python3.11 --version
```

### Option B — pyenv (if you need version control)
```bash
curl https://pyenv.run | bash

echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(pyenv init -)"' >> ~/.bashrc
source ~/.bashrc

pyenv install 3.11.9
pyenv global 3.11.9
python --version
```

---

## Step 4: Configure Git + GitHub SSH Key

```bash
git config --global user.name "Matt Milne"
git config --global user.email "your-email@example.com"

ssh-keygen -t ed25519 -C "your-email@example.com"
cat ~/.ssh/id_ed25519.pub
```

Copy the output → GitHub → **Settings → SSH and GPG keys → New SSH key**

Test:
```bash
ssh -T git@github.com
```

---

## Step 5: Clone the Repo

```bash
cd ~
git clone git@github.com:YourUsername/trading-bot-v3.git
cd trading-bot-v3
```

---

## Step 6: Python Virtual Environment + Dependencies

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Step 7: Create the .env File

```bash
nano .env
```

Paste:
```
ALPACA_PAPER_KEY=your_paper_api_key
ALPACA_PAPER_SECRET=your_paper_secret_key
ALPACA_LIVE_KEY=
ALPACA_LIVE_SECRET=
OPENAI_API_KEY=your_openai_key
DISCORD_WEBHOOK_URL=your_discord_webhook_url
TRADING_MODE=paper
```

Save: `Ctrl+O` → `Enter` → `Ctrl+X`

Lock permissions:
```bash
chmod 600 .env
```

---

## Step 8: Set Timezone to UTC

```bash
sudo timedatectl set-timezone UTC
timedatectl
```

Python handles ET conversion internally for market hours logic. Verify alignment:
```bash
# Server UTC time
date -u

# What that is in ET
TZ="America/New_York" date

# What that is in AEST
TZ="Australia/Brisbane" date
```

**US Market hours reference:**
| Event | ET | UTC | AEST |
|---|---|---|---|
| Market open | 09:30 | 14:30 | 00:30 (+1 day) |
| Market close | 16:00 | 21:00 | 07:00 |

The bot trades while you're asleep — 12:30am to 7:00am AEST.

---

## Step 9: Create Log Directory

```bash
mkdir -p ~/trading-bot-v3/data/logs
```

---

## Step 10: Alpaca Connection Test

```bash
python -c "
from alpaca.trading.client import TradingClient
import os
from dotenv import load_dotenv
load_dotenv()
client = TradingClient(os.getenv('ALPACA_PAPER_KEY'), os.getenv('ALPACA_PAPER_SECRET'), paper=True)
clock = client.get_clock()
print(client.get_account())
print(f'Market open: {clock.is_open}')
print(f'Next open: {clock.next_open}')
print(f'Next close: {clock.next_close}')
"
```

Account details + clock info printed = wired up correctly.

---

## Step 11: Run as a Persistent systemd Service

Create the service file:
```bash
sudo nano /etc/systemd/system/trading-bot-v3.service
```

Paste:
```ini
[Unit]
Description=Trading Bot V3
After=network.target

[Service]
Type=simple
User=ec2-user
WorkingDirectory=/home/ec2-user/trading-bot-v3
Environment="PATH=/home/ec2-user/trading-bot-v3/venv/bin"
ExecStart=/home/ec2-user/trading-bot-v3/venv/bin/python main.py
Restart=always
RestartSec=10
StandardOutput=append:/home/ec2-user/trading-bot-v3/data/logs/bot.log
StandardError=append:/home/ec2-user/trading-bot-v3/data/logs/error.log

[Install]
WantedBy=multi-user.target
```

Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable trading-bot-v3
sudo systemctl start trading-bot-v3
sudo systemctl status trading-bot-v3
```

---

## Step 12: Create the Deploy Script

Save this on EC2 so every future update is a single command:

```bash
nano ~/deploy.sh
```

Paste:
```bash
#!/bin/bash
echo "🛑 Stopping trading-bot-v3..."
sudo systemctl stop trading-bot-v3

echo "📥 Pulling latest from GitHub..."
cd ~/trading-bot-v3
git pull origin main

echo "📦 Installing any new dependencies..."
source venv/bin/activate
pip install -r requirements.txt --quiet

echo "🚀 Starting trading-bot-v3..."
sudo systemctl start trading-bot-v3
sleep 2
sudo systemctl status trading-bot-v3

echo "📋 Live log (Ctrl+C to exit):"
tail -f ~/trading-bot-v3/data/logs/bot.log
```

Make it executable:
```bash
chmod +x ~/deploy.sh
```

---

## Step 13: Log Monitoring

```bash
# Live bot output
tail -f ~/trading-bot-v3/data/logs/bot.log

# Errors only
tail -f ~/trading-bot-v3/data/logs/error.log

# Last 100 lines
tail -n 100 ~/trading-bot-v3/data/logs/bot.log

# systemd status
sudo systemctl status trading-bot-v3

# systemd journal
sudo journalctl -u trading-bot-v3 -f
```

---

## Step 14: Security Hardening

```bash
# Block brute-force SSH attempts
sudo dnf install fail2ban -y
sudo systemctl enable fail2ban --now

# Disable password SSH (key-only login)
sudo nano /etc/ssh/sshd_config
# Confirm line: PasswordAuthentication no
sudo systemctl restart sshd

# In AWS Console: restrict Security Group SSH inbound to your IP only
```

---

## Step 15: AWS Cost Watch

Set a billing alert in **AWS Console → Billing → Budgets → Create budget**
Recommended: $40/month alert (covers t3.medium + data transfer buffer).

Start/stop instance from your Mac (requires AWS CLI):
```bash
aws ec2 stop-instances --instance-ids i-xxxxxxxxx
aws ec2 start-instances --instance-ids i-xxxxxxxxx
```

---

---

# Updating the Bot — Pull & Deploy Process

---

## The Standard Update Flow

### On Your Mac (develop & push)
```bash
cd ~/path/to/trading-bot-v3

# Make your changes in Cursor / Claude Code
git add .
git commit -m "feat: describe what changed"
git push origin main
```

### On EC2 (one command)
```bash
~/deploy.sh
```

That's it. The deploy script handles stop → pull → pip install → restart → live log.

---

## When to Stop the Bot Before Pulling

| Change Type | Stop Bot First? | Why |
|---|---|---|
| Config values (`config.py`) | ✅ Yes | Bot reads config at startup |
| Signal logic changes | ✅ Yes | Avoid mid-session logic mismatch |
| New pip packages (`requirements.txt`) | ✅ Yes | Must reinstall before restart |
| Bug fixes | ✅ Yes | Safest default |
| `.env` changes | ✅ Yes | Env vars loaded at startup |
| README / docs only | ❌ No | No runtime impact |

**Default rule: always stop before pulling.** The deploy script does this automatically.

---

## Rollback to a Previous Version

If a new build breaks something:

```bash
sudo systemctl stop trading-bot-v3

cd ~/trading-bot-v3

# View recent commits
git log --oneline -10

# Roll back to a specific commit
git checkout <commit-hash>

sudo systemctl start trading-bot-v3
tail -f ~/trading-bot-v3/data/logs/bot.log
```

To return to latest after fixing:
```bash
git checkout main
~/deploy.sh
```

---

## Updating Only the .env (Credentials / API Keys)

The `.env` is **not in Git** (it's in `.gitignore`). Edit directly on EC2:

```bash
sudo systemctl stop trading-bot-v3
nano ~/trading-bot-v3/.env
sudo systemctl start trading-bot-v3
```

---

## Checking What Version Is Running

```bash
cd ~/trading-bot-v3
git log --oneline -1
```

Shows the exact commit hash and message of what's currently deployed.

---

## Checking Server Health

```bash
# Memory usage — confirm FinBERT + CNN not exhausting 4GB
free -m

# CPU usage
htop

# Disk space
df -h

# Check trades DB
sqlite3 ~/trading-bot-v3/data/trades.db "SELECT * FROM trades ORDER BY timestamp DESC LIMIT 10;"
```

---

## Common Commands Cheat Sheet

| Action | Command |
|---|---|
| SSH in | `ssh -i ~/.ssh/your-key.pem ec2-user@<ip>` |
| Deploy latest build | `~/deploy.sh` |
| Stop bot | `sudo systemctl stop trading-bot-v3` |
| Start bot | `sudo systemctl start trading-bot-v3` |
| Restart bot | `sudo systemctl restart trading-bot-v3` |
| View live logs | `tail -f ~/trading-bot-v3/data/logs/bot.log` |
| View errors | `tail -f ~/trading-bot-v3/data/logs/error.log` |
| Check running version | `cd ~/trading-bot-v3 && git log --oneline -1` |
| Check market clock | `TZ="America/New_York" date` |
| Check DB | `sqlite3 ~/trading-bot-v3/data/trades.db` |
| Check memory | `free -m` |
| Check disk | `df -h` |
| Rollback | `git checkout <commit-hash>` |

---

*Last updated: April 2026 | Repo: trading-bot-v3 | Instance: t3.medium | OS: Amazon Linux 2023 | Region: us-east-1*
