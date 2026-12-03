# Практика 2 — эксперименты с обучением PandaPickCube (RSL-RL PPO)

Курс «Физический ИИ» (Яндекс Практикум), спринт 3, тема «Практика 2».
Код — шаблон курса `ap-physicalai-1` (коммиты автора курса в истории репозитория) и мои изменения для экспериментов.

## Что сделано

| Файл | Изменение |
|---|---|
| `train.py` | флаги `--override "<строка кода>"` и `--learning_rate`: изменение конфигурации задаётся **точной строкой кода**, которая выполняется перед `registry.load(...)` (то же, что вписать её в `train.py`), и сохраняется в `logs/<exp>/config.json` |
| `practice2_colab.ipynb` | запуск всех экспериментов в Google Colab через `train.py` и `inference.py` (генерируется `scripts/make_colab_notebook.py`) |
| `.gitignore` | в репозиторий попадают результаты экспериментов (без промежуточных чекпоинтов) |
| `logs/<exp>/` | `config.json`, `train_output.txt`, TensorBoard-события, `model_final.pt`, `inference_output.txt`, `inference.mp4`, `results.json` |

Обучение — в Google Colab (GPU), т. к. на компьютере нет Linux/Docker с CUDA; это поток «CPU-образ + Colab» из урока
«Установка и подготовка среды». Колонка «Команда запуска» — команда, которую ноутбук выполняет в клоне репозитория.

## План экспериментов (одно изменение за раз)

| Эксперимент | Изменения в коде | Команда запуска |
|---|---|---|
| baseline | — | `python3 train.py --exp_name baseline` |
| max_iters_500 | — | `python3 train.py --exp_name max_iters_500 --max_iters 500` |
| box_target_strong | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong --override "env_cfg.reward_config.scales.box_target = 40.0"` |
| qpos_strong | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong --override "env_cfg.reward_config.scales.robot_target_qpos = 30.0"` |
| no_floor_collision_x10 | `env_cfg.reward_config.scales.no_floor_collision = 2.5` | `python3 train.py --exp_name no_floor_collision_x10 --override "env_cfg.reward_config.scales.no_floor_collision = 2.5"` |

SR — `python3 inference.py --checkpoint logs/<exp>/model_<последний>.pt --episodes 10` (успех: куб в 0,05 м от цели в конце эпизода).

Параметр масштаба — вариант Б урока 4 (`max_iters` вдвое меньше): на бесплатном T4 одна итерация занимает ≈ 4 с,
полный запуск — ≈ 65 мин, а сессия Colab ограничена ≈ 4 ч, поэтому важнее сократить время, чем память.
Запуски выполняет `scripts/colab_runner.py` (вызывается из ноутбука): результаты каждого эксперимента сразу
отправляются в репозиторий, а новая сессия пропускает уже готовые эксперименты.

## Самостоятельный эксперимент: гипотеза (записана до запуска)

- **Параметр:** `env_cfg.reward_config.scales.no_floor_collision` — вес вспомогательной компоненты награды
  «рука не касается пола» (бинарный сигнал: 1 — нет касания, 0 — касание); задаётся в `train.py` перед `registry.load(...)`.
- **Изменение:** 0.25 → **2.5** (×10).
- **Ожидание по mean_reward:** **вырастет** относительно baseline. Почти на каждом шаге рука пол не касается, поэтому
  компонента даёт почти постоянную добавку ≈ 2.5 вместо ≈ 0.25 за шаг — суммарная награда растёт «бесплатно».
- **Ожидание по SR:** **близко к baseline** (в пределах ±1–2 из 10), возможно немного ниже.
- **Обоснование:** в отличие от `robot_target_qpos` (опыт B), эта компонента не противоречит задаче: рука может решать
  PickCube, не касаясь пола, поэтому максимум награды по-прежнему достигается доставкой куба. Но вес вспомогательной
  компоненты теперь сопоставим с `gripper_box` (4.0), а захват куба со стола требует подводить гриппер близко к
  поверхности — штраф за касание делает подход осторожнее, что может слегка снизить SR. Ожидаю расхождение метрик:
  рост mean_reward при неизменном или чуть меньшем SR.

## Результаты

_Заполняются после обучения._
