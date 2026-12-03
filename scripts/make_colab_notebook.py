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
## 1. Установка зависимостей

`playground==0.1.0` и `mujoco`/`mujoco-mjx` 3.5.0 — как в `environment/Dockerfile` курса. Отличия от образа,
связанные со средой Colab (Python 3.13):
- PyTorch и JAX с CUDA **не переустанавливаются** — используются сборки, которые уже стоят в Colab.
  torch 2.6.0 cu124 и `jax[cuda12]==0.6.2` из Dockerfile здесь ломаются: второй CUDA-плагин JAX
  конфликтует с предустановленным (`PJRT_Api already exists`), а torch не находит свои CUDA-библиотеки.
  Поэтому версия JAX закрепляется на установленной, чтобы pip её не заменил;
- `playground` 1.x больше не содержит extra `learning`, а `rsl-rl-lib` в 0.1.0 не закреплён — ставится
  RSL-RL 5.x, в котором есть используемые `config.py` модули `rsl_rl.models.mlp_model` и
  `rsl_rl.modules.distribution`.
"""),
    code("""
import importlib.metadata as md, subprocess
JAX_V, JAXLIB_V = md.version("jax"), md.version("jaxlib")
print("JAX в Colab:", JAX_V, JAXLIB_V)
%pip install -q "playground==0.1.0" "rsl-rl-lib>=5,<6" mujoco==3.5.0 mujoco-mjx==3.5.0 "jax=={JAX_V}" "jaxlib=={JAXLIB_V}" "imageio[ffmpeg]" tensorboard pytest
for p in ["torch", "playground", "rsl-rl-lib", "jax", "jaxlib", "mujoco", "mujoco-mjx", "warp-lang", "numpy"]:
    try: print(f"{p:12s}", md.version(p))
    except md.PackageNotFoundError: print(f"{p:12s}", "НЕ УСТАНОВЛЕН")
!pip list 2>/dev/null | grep -i "jax-cuda"
# Проверка в отдельном процессе — так же, как будет запускаться train.py.
chk = subprocess.run(["python3", "-c",
    "import torch, jax, rsl_rl.runners, mujoco_playground; "
    "from rsl_rl.models.mlp_model import MLPModel; "
    "print('torch cuda:', torch.cuda.is_available(), '| jax:', jax.devices()); "
    "assert torch.cuda.is_available() and jax.devices()[0].platform == 'gpu'"],
    capture_output=True, text=True)
print(chk.stdout, chk.stderr[-3000:])
assert chk.returncode == 0, "Импорт/GPU-проверка не прошла — см. ошибку выше"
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

Все запуски делает `scripts/colab_runner.py`: сначала печатает одноразовый код GitHub
(ввести на https://github.com/login/device), затем по очереди обучает и проверяет эксперименты
(одно изменение относительно baseline) и **сразу отправляет результаты каждого в репозиторий**.
Уже готовые эксперименты (есть `logs/<exp>/results.json` в репозитории) пропускаются — после
отключения Colab достаточно снова выполнить ноутбук.
"""),
    code("""
!cd /content/ap-physicalai-1 && git pull -q && python3 -u scripts/colab_runner.py
"""),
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
