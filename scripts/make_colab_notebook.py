"""Generate practice2_colab.ipynb — runs all Practice 2 experiments in Google Colab.

Usage (from the repo root): python scripts/make_colab_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/Lexuseg/ap-physicalai-1"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


cells = [
    md("""
# Практика 2 — эксперименты с обучением PandaPickCube (Google Colab)

Ноутбук запускает все эксперименты Практики 2 подряд **через `train.py` и `inference.py` из репозитория**
(те же скрипты, что в контейнере), поэтому команды в таблице README воспроизводятся один в один.

Для каждого эксперимента в `logs/<exp_name>/` сохраняются:
`config.json`, `train_output.txt` (полный вывод обучения), TensorBoard-события, `model_final.pt`
(последний чекпоинт), `inference_output.txt` (10 эпизодов, SR) и `inference.mp4`, а также `results.json`.

**Перед запуском:** Runtime → Change runtime type → **GPU**. Ячейки выполняются сверху вниз;
готовые эксперименты при повторном запуске пропускаются.
"""),
    md("""
## 1. Установка зависимостей — версии из `environment/Dockerfile`

Без закрепления версий pip ставит `playground` 1.x, где нет extra `learning` (RSL-RL), поэтому
версии взяты из GPU-образа курса.
"""),
    code("""
%pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
%pip install -q "playground[learning]==0.1.0"
%pip install -q -U "jax[cuda12]==0.6.2"
%pip install -q mujoco==3.5.0 mujoco-mjx==3.5.0 numpy==2.2.6 "imageio[ffmpeg]==2.37.3" tensorboard pytest
import importlib.metadata as md
for p in ["torch", "playground", "jax", "mujoco", "mujoco-mjx", "rsl-rl-lib", "numpy"]:
    try: print(p, md.version(p))
    except md.PackageNotFoundError: print(p, "НЕ УСТАНОВЛЕН")
"""),
    md("## 2. Репозиторий и окружение"),
    code(f"""
import os, subprocess
REPO_URL = "{REPO_URL}"
REPO_DIR = "/content/ap-physicalai-1"
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
os.chdir(REPO_DIR)
subprocess.run(["git", "pull", "--ff-only"], check=False)
os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["PYTHONUNBUFFERED"] = "1"
print("cwd:", os.getcwd())
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python3 -c "import jax, torch; print(jax.devices(), torch.cuda.is_available())"
"""),
    md("""
## 3. Эксперименты

Одно изменение за раз относительно baseline. Строки `--override` — это ровно те строки кода,
которые по уроку вставляются в `train.py` перед `registry.load(...)`.
"""),
    code("""
EXPERIMENTS = [
    # name,               extra train.py flags
    ("baseline",          []),
    ("num_envs_2048",     ["--num_envs", "2048"]),
    ("box_target_strong", ["--override", "env_cfg.reward_config.scales.box_target = 40.0"]),
    ("qpos_strong",       ["--override", "env_cfg.reward_config.scales.robot_target_qpos = 30.0"]),
    # Самостоятельный эксперимент (урок 7) — гипотеза записана в README до запуска.
    ("no_floor_collision_x10", ["--override", "env_cfg.reward_config.scales.no_floor_collision = 2.5"]),
]
"""),
    code(r'''
import glob, json, re, shutil, time

def stream(cmd, log_path, show_every=50):
    """Запускает команду, пишет полный вывод в файл, в ячейку — каждую show_every-ю итерацию."""
    with open(log_path, "w") as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line)
            m = re.search(r"Learning iteration (\d+)/(\d+)", line)
            if m and int(m.group(1)) % show_every == 0:
                print(line.strip(), flush=True)
            elif any(k in line for k in ("Override", "learning_rate:", "Эпизод", "Итого",
                                           "Обучение завершено", "Error", "Traceback")):
                print(line.rstrip(), flush=True)
        return p.wait()

def last_mean_reward(text):
    vals = re.findall(r"Mean reward:\s*([-\d.]+)", text)
    return float(vals[-1]) if vals else None

def run_experiment(name, flags):
    out = f"logs/{name}"
    if os.path.exists(f"{out}/results.json"):
        print(f"[{name}] уже готов — пропуск"); return json.load(open(f"{out}/results.json"))
    os.makedirs(out, exist_ok=True)
    cmd = ["python3", "train.py", "--exp_name", name] + flags
    print(f"\n===== {name}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    rc = stream(cmd, f"{out}/train_output.txt")
    train_s = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"train.py завершился с кодом {rc}; см. {out}/train_output.txt")
    text = open(f"{out}/train_output.txt").read()
    ckpts = sorted(glob.glob(f"{out}/model_*.pt"), key=lambda p: int(re.findall(r"model_(\d+)", p)[0]))
    last = ckpts[-1]
    shutil.copy(last, f"{out}/model_final.pt")
    icmd = ["python3", "inference.py", "--checkpoint", last, "--episodes", "10",
            "--record", f"{out}/inference.mp4"]
    rc = stream(icmd, f"{out}/inference_output.txt")
    itext = open(f"{out}/inference_output.txt").read()
    sr = re.search(r"success rate = (\d+)/(\d+)", itext)
    grasp = re.search(r"захватов (\d+)/(\d+)", itext)
    m = re.search(r"Обучение завершено за (\d+) с", text)
    res = dict(
        exp_name=name, command=" ".join(cmd), flags=flags,
        final_mean_reward=last_mean_reward(text),
        train_time_s=int(m.group(1)) if m else int(train_s),
        last_checkpoint=os.path.basename(last),
        success=int(sr.group(1)) if sr else None, episodes=int(sr.group(2)) if sr else None,
        grasps=int(grasp.group(1)) if grasp else None,
        inference_rc=rc,
    )
    json.dump(res, open(f"{out}/results.json", "w"), indent=2, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    return res
'''),
    code("""
results = []
for name, flags in EXPERIMENTS:
    results.append(run_experiment(name, flags))
for r in results:
    print(f"{r['exp_name']:24s} mean_reward={r['final_mean_reward']}  SR={r['success']}/{r['episodes']}  "
          f"time={r['train_time_s']} s")
"""),
    md("""
## 4. Сохранить результаты в GitHub

GitHub device flow: ячейка печатает одноразовый код — его нужно ввести на https://github.com/login/device
(владелец репозитория). Токен хранится только в памяти этой сессии Colab.
"""),
    code(r'''
import json as _json, time as _time, urllib.parse, urllib.request
CLIENT_ID = "178c6fc778ccc68e1d6a"  # публичный client_id GitHub CLI

def _post(url, data):
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(),
                                 headers={"Accept": "application/json"})
    return _json.load(urllib.request.urlopen(req))

dev = _post("https://github.com/login/device/code", {"client_id": CLIENT_ID, "scope": "repo"})
print("Откройте https://github.com/login/device и введите код:", dev["user_code"], flush=True)
token = None
while token is None:
    _time.sleep(dev.get("interval", 5))
    r = _post("https://github.com/login/oauth/access_token",
              {"client_id": CLIENT_ID, "device_code": dev["device_code"],
               "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})
    if "access_token" in r: token = r["access_token"]
    elif r.get("error") not in ("authorization_pending", "slow_down"): raise RuntimeError(r)
print("Авторизация получена.")
'''),
    code(r'''
subprocess.run(["git", "config", "user.name", "Lexuseg"], check=True)
subprocess.run(["git", "config", "user.email", "Lexuseg@users.noreply.github.com"], check=True)
subprocess.run(["git", "add", "-A", "logs"], check=True)
subprocess.run(["git", "commit", "-m", "Практика 2: результаты экспериментов (Colab)"], check=False)
url = REPO_URL.replace("https://", f"https://x-access-token:{token}@") + ".git"
r = subprocess.run(["git", "push", url, "HEAD:main"], capture_output=True, text=True)
print((r.stdout + r.stderr).replace(token, "***"))
'''),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
(ROOT / "practice2_colab.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote practice2_colab.ipynb with", len(cells), "cells")
