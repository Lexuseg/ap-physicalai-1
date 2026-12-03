"""Run all Practice 2 experiments in Colab and push each result to GitHub as soon as it is ready.

Usage (Colab cell, after the install cell of practice2_colab.ipynb):
    !cd /content/ap-physicalai-1 && git pull -q && python3 -u scripts/colab_runner.py

1. GitHub device flow: prints a one-time code for https://github.com/login/device
   (the token stays in this process's memory and is never printed).
2. For each experiment: python3 train.py ..., then inference.py on the last checkpoint
   (10 episodes, --record), results.json; then commit + push logs/<exp>/.
   Experiments whose logs/<exp>/results.json is already in the repo are skipped, so a new
   Colab session continues where the previous one stopped.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import time
import urllib.parse
import urllib.request

REPO = "https://github.com/Lexuseg/ap-physicalai-1"
CLIENT_ID = "178c6fc778ccc68e1d6a"  # GitHub CLI public OAuth client id

EXPERIMENTS = [
    # name,                    extra train.py flags (одно изменение относительно baseline)
    ("baseline",               []),
    ("box_target_strong",      ["--override", "env_cfg.reward_config.scales.box_target = 40.0"]),
    ("qpos_strong",            ["--override", "env_cfg.reward_config.scales.robot_target_qpos = 30.0"]),
    ("max_iters_500",          ["--max_iters", "500"]),
    # Самостоятельный эксперимент (урок 7); гипотеза записана в README до запуска.
    ("no_floor_collision_x10", ["--override", "env_cfg.reward_config.scales.no_floor_collision = 2.5"]),
]

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["PYTHONUNBUFFERED"] = "1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def post(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={"Accept": "application/json"})
    return json.load(urllib.request.urlopen(req))


def github_token():
    dev = post("https://github.com/login/device/code", {"client_id": CLIENT_ID, "scope": "repo"})
    log(f"GITHUB CODE: {dev['user_code']}  ->  {dev['verification_uri']}")
    while True:
        time.sleep(dev.get("interval", 5) + 1)
        r = post("https://github.com/login/oauth/access_token",
                 {"client_id": CLIENT_ID, "device_code": dev["device_code"],
                  "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
        if "access_token" in r:
            log("GitHub: авторизация получена")
            return r["access_token"]
        if r.get("error") not in ("authorization_pending", "slow_down"):
            raise SystemExit(f"device flow failed: {r.get('error')}")


def stream(cmd, path, show_every=50):
    with open(path, "w") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            f.write(line)
            m = re.search(r"Learning iteration (\d+)/(\d+)", line)
            if (m and int(m.group(1)) % show_every == 0) or any(
                    k in line for k in ("Override", "learning_rate:", "Эпизод", "Итого",
                                        "Обучение завершено", "Error", "Traceback")):
                log(line.strip())
        return p.wait()


def push(token, exp_dir, msg):
    url = REPO.replace("https://", f"https://x-access-token:{token}@") + ".git"
    subprocess.run(["git", "add", "-A", exp_dir], check=True)
    subprocess.run(["git", "commit", "-q", "-m", msg], check=False)
    for _ in range(3):
        subprocess.run(["git", "pull", "--rebase", "-q", url, "main"], capture_output=True)
        r = subprocess.run(["git", "push", "-q", url, "HEAD:main"], capture_output=True, text=True)
        if r.returncode == 0:
            log("push OK:", exp_dir)
            return
        log("push failed:", (r.stdout + r.stderr).replace(token, "***")[-300:])
        time.sleep(10)


def run(name, flags):
    out = f"logs/{name}"
    os.makedirs(out, exist_ok=True)
    for f in glob.glob(f"{out}/*"):  # частичные результаты прерванного запуска
        os.remove(f) if os.path.isfile(f) else shutil.rmtree(f)
    cmd = ["python3", "train.py", "--exp_name", name] + flags
    log("=====", " ".join(cmd))
    t0 = time.time()
    if stream(cmd, f"{out}/train_output.txt") != 0:
        raise SystemExit(f"train.py failed, see {out}/train_output.txt")
    text = open(f"{out}/train_output.txt").read()
    ckpts = sorted(glob.glob(f"{out}/model_*.pt"), key=lambda p: int(re.findall(r"model_(\d+)", p)[0]))
    last = ckpts[-1]
    shutil.copy(last, f"{out}/model_final.pt")
    for p in ckpts:  # в репозиторий идёт только model_final.pt
        os.remove(p)
    shutil.copy(f"{out}/model_final.pt", last)  # inference.py читает исходное имя
    irc = stream(["python3", "inference.py", "--checkpoint", last, "--episodes", "10",
                  "--record", f"{out}/inference.mp4"], f"{out}/inference_output.txt")
    os.remove(last)
    itext = open(f"{out}/inference_output.txt").read()
    sr = re.search(r"success rate = (\d+)/(\d+)", itext)
    grasp = re.search(r"захватов (\d+)/(\d+)", itext)
    rew = re.findall(r"Mean reward:\s*([-\d.]+)", text)
    m = re.search(r"Обучение завершено за (\d+) с", text)
    res = dict(exp_name=name, command=" ".join(cmd), flags=flags,
               final_mean_reward=float(rew[-1]) if rew else None,
               train_time_s=int(m.group(1)) if m else int(time.time() - t0),
               last_checkpoint=os.path.basename(last),
               success=int(sr.group(1)) if sr else None, episodes=int(sr.group(2)) if sr else None,
               grasps=int(grasp.group(1)) if grasp else None, inference_rc=irc)
    json.dump(res, open(f"{out}/results.json", "w"), indent=2, ensure_ascii=False)
    log("RESULT", json.dumps(res, ensure_ascii=False))
    return out


subprocess.run(["pkill", "-f", "train.py"], check=False)      # остатки прерванной ячейки
subprocess.run(["pkill", "-f", "inference.py"], check=False)
subprocess.run(["git", "config", "user.name", "Lexuseg"], check=True)
subprocess.run(["git", "config", "user.email", "Lexuseg@users.noreply.github.com"], check=True)
token = github_token()
subprocess.run(["git", "pull", "-q", REPO.replace("https://", f"https://x-access-token:{token}@") + ".git", "main"],
               capture_output=True)
for name, flags in EXPERIMENTS:
    if os.path.exists(f"logs/{name}/results.json"):
        log(f"[{name}] уже в репозитории — пропуск")
        continue
    out = run(name, flags)
    push(token, out, f"Практика 2: результаты {name} (Colab)")
log("Все эксперименты завершены.")
