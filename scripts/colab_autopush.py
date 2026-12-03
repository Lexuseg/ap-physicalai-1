"""Background pusher for Colab: commits each finished experiment (logs/<exp>/results.json) to GitHub.

Run in the Colab terminal while practice2_colab.ipynb trains:
    cd /content/ap-physicalai-1 && git pull -q && nohup python3 scripts/colab_autopush.py > /content/autopush.log 2>&1 &
    sleep 5; cat /content/autopush.log

GitHub device flow: the log shows a one-time code to enter at https://github.com/login/device.
The token stays in this process's memory only and is never printed.
"""
import glob
import json
import os
import subprocess
import time
import urllib.parse
import urllib.request

CLIENT_ID = "178c6fc778ccc68e1d6a"  # GitHub CLI public OAuth client id
REPO = "https://github.com/Lexuseg/ap-physicalai-1"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def post(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={"Accept": "application/json"})
    return json.load(urllib.request.urlopen(req))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


dev = post("https://github.com/login/device/code", {"client_id": CLIENT_ID, "scope": "repo"})
log("CODE", dev["user_code"], "->", dev["verification_uri"])
token = None
while token is None:
    time.sleep(dev.get("interval", 5) + 1)
    r = post("https://github.com/login/oauth/access_token",
             {"client_id": CLIENT_ID, "device_code": dev["device_code"],
              "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
    if "access_token" in r:
        token = r["access_token"]
    elif r.get("error") not in ("authorization_pending", "slow_down"):
        raise SystemExit(f"device flow failed: {r.get('error')}")
log("authorized")

subprocess.run(["git", "config", "user.name", "Lexuseg"], check=True)
subprocess.run(["git", "config", "user.email", "Lexuseg@users.noreply.github.com"], check=True)
url = REPO.replace("https://", f"https://x-access-token:{token}@") + ".git"
pushed = set()
while True:
    done = sorted(os.path.dirname(p) for p in glob.glob("logs/*/results.json"))
    new = [d for d in done if d not in pushed]
    for d in new:
        subprocess.run(["git", "add", "-A", d], check=True)
        msg = f"Практика 2: результаты {os.path.basename(d)} (Colab)"
        c = subprocess.run(["git", "commit", "-m", msg], capture_output=True, text=True)
        log("commit", d, "rc", c.returncode)
    if new:
        subprocess.run(["git", "pull", "--rebase", "-q", url, "main"], capture_output=True, text=True)
        r = subprocess.run(["git", "push", url, "HEAD:main"], capture_output=True, text=True)
        log("push rc", r.returncode, (r.stdout + r.stderr).replace(token, "***")[-300:])
        if r.returncode == 0:
            pushed.update(new)
    if os.path.exists("logs/.all_done") and not [d for d in done if d not in pushed]:
        log("all experiments pushed, exiting")
        break
    time.sleep(120)
