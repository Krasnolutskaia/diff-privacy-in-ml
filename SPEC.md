# SPEC.md: Спецификация проекта «Сдвиг логитов при дифференциально-приватном кредитном скоринге»

## 1. Главные правила (инварианты)

1. **Гибридная архитектура (минимум файлов):** один общий модуль `common.py` (создаётся и замораживается в День 1) + два независимых ноутбука: `author1_mlp.ipynb` и `author2_lr_cal.ipynb`.
2. **Единые данные и сплиты:** оба автора используют только готовые файлы из `data/processed/`, созданные запуском `python common.py`. Никаких своих `train_test_split`, `StandardScaler().fit(...)`, медиан по данным или `SMOTE`.
3. **Тест не трогаем:** обучение модели и оценка поправки никогда не видят строки `role == "test"`.
4. **Защита от обрыва сессии (Resume):** циклы обучения обязаны проверять `common.run_exists(run_id)` и пропускать уже посчитанные запуски.
5. **Сравнение только внутри модели:** `LR` использует чистую $\varepsilon$-DP, `MLP` — приближённую $(\varepsilon, \delta)$-DP. Стратегии сравниваются отдельно для LR и отдельно для MLP.

---

## 2. Структура проекта и окружение

```text
dp-credit-logit-shift/
├── SPEC.md
├── .gitignore
├── requirements.txt
├── common.py                     # Общий модуль (День 1): данные, сплиты, PRV-бюджет, I/O, валидация
├── author1_mlp.ipynb             # Ноутбук Автора 1: MLP, опыт клиппинг/шум, диагностика (MLP и LR)
├── author2_lr_cal.ipynb          # Ноутбук Автора 2: LR, калибраторы (LR и MLP), оценка стратегий
├── data/
│   ├── raw/                      # Скачивается вручную с Kaggle (не пушить в Git)
│   │   ├── cs-training.csv       # Give Me Some Credit (150 000 строк)
│   │   └── UCI_Credit_Card.csv   # UCI Default Credit (30 000 строк)
│   └── processed/                # Создаётся автоматически при запуске `python common.py`
│       ├── gmsc_features.parquet
│       ├── gmsc_splits.parquet
│       ├── uci_features.parquet
│       └── uci_splits.parquet
└── results/
    ├── runs/                     # Общая точка обмена: {run_id}.parquet и {run_id}.json
    ├── diagnosis_summary.json    # Передаётся от Автора 1 к Автору 2 (оценки наклона a)
    ├── tables/                   # Итоговые CSV для статьи и слайдов
    └── figures/                  # Графики PNG
```

*Совет для Google Colab:* положите папку `dp-credit-logit-shift/` на общий Google Диск и смонтируйте её в первой ячейке обоих ноутбуков (`drive.mount(...)` + `os.chdir(...)`) — тогда папка `results/runs/` синхронизируется автоматически.

### Окружение (`requirements.txt`, Python 3.10 или 3.11)

```text
numpy==1.26.4
pandas==2.2.2
pyarrow==16.1.0
scipy==1.13.1
scikit-learn==1.5.1
diffprivlib==0.6.5
torch==2.3.1
opacus==1.5.2
matplotlib==3.9.0
```

### Файл `.gitignore` (создаётся в День 1)

```gitignore
venv/
.venv/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
data/raw/
data/processed/
results/runs/
```

---

## 3. Точная спецификация `common.py` (День 1)

### 3.1. Константы

* `DATASETS = ["gmsc", "uci"]`
* `SPLIT_SEEDS = {0: 42, 1: 43, 2: 44, 3: 45, 4: 46}` (5 общих разбиений).
* `EPSILONS = [None, 0.1, 1.0, 10.0]` (`None` = обычная модель, тег `NP`; иначе `0p1`, `1p0`, `10p0`).
* `DELTA = {"gmsc": 1e-6, "uci": 1e-5}` (для `MLP`; для `LR` всегда `0.0`).
* `COST_FN = 10.0`, `COST_FP = 1.0`, `T0_PROB = 1.0 / 11.0`, `T0_LOGIT = -math.log(10.0)` ($\approx -2.302585$).
* `LOGIT_CLIP_B = 6.0` (обрезка логитов перед калибровкой).
* `CAL_Q = 0.05`, `CAL_STEPS = 50` (фиксированные параметры калибратора DP-SGD для MLP).

### 3.2. Предобработка и генерация `data/processed/` (`prepare_all_data()` и `load_dataset(name)`)

Все признаки приводятся к `[-1, 1]` по фиксированным константам, после чего матрица (`float32`) делится на $\sqrt{d}$. Это гарантирует $\|x_i\|_2 \le 1.0$ (`data_norm = 1.0` для `diffprivlib`) и подаёт одинаковый вход в LR и MLP.

* **`gmsc` (из `data/raw/cs-training.csv`, таргет `SeriousDlqin2yrs`, $d = 12$):**
  * Удалить безымянный индексный столбец (`Unnamed: 0`), если он есть.
  * `RevolvingUtilizationOfUnsecuredLines`: clip `[0, 2]` $\to$ `[-1, 1]`.
  * `age`: clip `[18, 100]` $\to$ `[-1, 1]`.
  * `NumberOfTime30-59DaysPastDueNotWorse`, `NumberOfTimes90DaysLate`, `NumberRealEstateLoansOrLines`, `NumberOfTime60-89DaysPastDueNotWorse`: clip `[0, 15]` $\to$ `[-1, 1]`.
  * `NumberOfOpenCreditLinesAndLoans`: clip `[0, 40]` $\to$ `[-1, 1]`.
  * `DebtRatio`: clip `[0, 10]` $\to$ `log1p` $\to$ `[-1, 1]`.
  * `MonthlyIncome`: `NaN -> 0`, clip `[0, 50000]` $\to$ `log1p` $\to$ `[-1, 1]` + индикатор пропуска `MonthlyIncome_missing` (`+1.0` / `-1.0`).
  * `NumberOfDependents`: `NaN -> 0`, clip `[0, 10]` $\to$ `[-1, 1]` + индикатор пропуска `NumberOfDependents_missing` (`+1.0` / `-1.0`).
  * Разделить все 12 столбцов на $\sqrt{12}$.

* **`uci` (из `data/raw/UCI_Credit_Card.csv`, удалить `ID`, таргет `default.payment.next.month`, $d = 28$):**
  * `SEX`: `1 -> +1.0`, иначе `-1.0`.
  * `EDUCATION`: всё кроме `{1, 2, 3} -> 4`, фиксированный one-hot (`+1.0 / -1.0`, 4 столбца).
  * `MARRIAGE`: всё кроме `{1, 2} -> 3`, фиксированный one-hot (`+1.0 / -1.0`, 3 столбца).
  * `LIMIT_BAL`: clip `[0, 1e6]` $\to$ `log1p` $\to$ `[-1, 1]`; `AGE`: clip `[18, 90]` $\to$ `[-1, 1]`; `PAY_0..PAY_6`: clip `[-2, 8]` $\to$ `[-1, 1]`.
  * `BILL_AMT1..6`: clip `[-1e5, 1e6]` $\to$ `sign(x)*log1p(|x|)` $\to$ `[-1, 1]`; `PAY_AMT1..6`: clip `[0, 5e5]` $\to$ `log1p` $\to$ `[-1, 1]`.
  * Разделить все 28 столбцов на $\sqrt{28}$.

* **Функции данных в `common.py`:**
  * `prepare_all_data()`: читает `data/raw/*.csv`, применяет предобработку, генерирует 5 стратифицированных сплитов (`StratifiedShuffleSplit(test_size=0.20, random_state=seed)` $\to$ `train_full`/`test`, а внутри `train_full` ещё `StratifiedShuffleSplit(test_size=0.10, random_state=seed+1000)` $\to$ `train_model`/`train_cal`) и сохраняет 4 файла в `data/processed/`:
    * `{dataset}_features.parquet`: колонки `row_id (int64)`, `y_true (int8)` и признаки `f0..f{d-1} (float32)`.
    * `{dataset}_splits.parquet`: колонки `row_id (int64)`, `split_id (int8)`, `role_full ("train_full"|"test")`, `role_sep ("train_model"|"train_cal"|"test")`.
  * `load_dataset(name)` $\to$ `(X, y, splits_df)`: читает готовые файлы из `data/processed/` (если их нет — бросает понятную ошибку с подсказкой запустить `python common.py`).

### 3.3. Планировщик бюджета (`plan_lr_eps(...)` и `plan_mlp_sigmas(...)`)

* **`plan_lr_eps(strategy, target_eps)`** (чистая $\varepsilon$-DP):
  * `no_calib` $\to$ `(target_eps, 0.0)`
  * `separate_split` $\to$ `(target_eps, target_eps)` (параллельная композиция)
  * `reuse` $\to$ `(0.9 * target_eps, 0.1 * target_eps)` (линейная композиция)
* **`plan_mlp_sigmas(dataset, strategy, target_eps, n_train, batch_size, epochs)`** (`Opacus PRVAccountant`, Правка 1):
  * `q_model = batch_size / n_train`, `steps_model = epochs * (n_train // batch_size)`.
  * `no_calib`: бинарный поиск `sigma_model` в `PRVAccountant` под `(target_eps, delta)`; `sigma_cal = None`.
  * `separate_split`: `sigma_model` и `sigma_cal` (для `CAL_Q=0.05`, `CAL_STEPS=50`) подбираются независимо под полный `(target_eps, delta)`.
  * `reuse`:
    1. Подобрать `sigma_cal` для `(sigma_cal, 0.05, 50)` под `0.3 * target_eps` ($\approx 10\%$ квадратичного бюджета).
    2. Подобрать `sigma_model` бинарным поиском в `PRVAccountant` так, чтобы **совместная история** `[(sigma_model, q_model, steps_model), (sigma_cal, 0.05, 50)]` давала итоговый `get_epsilon(delta) <= target_eps - 1e-4`.
  * Возвращает словарь с полями `sigma_model`, `sigma_cal`, `q_model`, `steps_model`, `verified_total_eps`.

### 3.4. Формат обмена и самотест (`common.py`)

* `make_run_id(dataset, model, strategy, target_eps, split_id)` $\to$ `{dataset}__{model}__{strategy}__eps{tag}__split{s}`.
* `run_exists(run_id)` $\to$ `bool` (проверяет наличие `.parquet` и `.json` в `results/runs/`).
* `save_run(run_id, df_pred, meta_dict)` и `load_run(run_id)`:
  * `.parquet`: все 100% строк датасета, колонки `row_id`, `role` (`train_full`/`train_model`/`train_cal`/`test`), `y_true`, `logit`.
  * `.json`: поля `dataset`, `model`, `strategy`, `split_id`, `target_epsilon`, `delta`, `sigma_model`, `q_model`, `steps_model`, `sigma_cal`, `eps_model`, `eps_cal`, `verified_total_eps`.
* `validate_runs(model)`: проверяет наличие всех 100 пар файлов в `results/runs/`, отсутствие `NaN`/`inf` в `logit`, точное совпадение числа строк и соблюдение `verified_total_eps <= target_epsilon + 1e-3`. При ошибке бросает `AssertionError` с понятным списком проблем.
* **Блок `if __name__ == "__main__":`** в `common.py` обязан:
  1. Вызвать `prepare_all_data()` (создать `data/processed/*.parquet`).
  2. Проверить инварианты: `||x_i||_2 <= 1.0 + 1e-6`, отсутствие `NaN`, непересечение `train_model` / `train_cal` / `test`, корректность `plan_mlp_sigmas` для `eps=1.0` и `eps=0.1`.
  3. Вывести `common.py: data/processed/ created and all self-tests passed!`.

---

## 4. Структура ноутбука Автора 1 (`author1_mlp.ipynb`)

1. **Ячейка 1 — Настройка:** импорты, `import common`, выбор устройства (`cuda` / `cpu`), опциональное монтирование Google Диска.
2. **Ячейка 2 — Модель и функция обучения MLP:**
   * Архитектура: `Linear(d, 64) -> ReLU -> Linear(64, 32) -> ReLU -> Linear(32, 1)` (строго без `BatchNorm`/`Dropout`), `BCEWithLogitsLoss()`, `Adam(lr=1e-3)`, `epochs=10`, `max_grad_norm=1.0`, `batch_size=512` (`gmsc`) / `256` (`uci`).
   * Для DP: `PrivacyEngine(accountant="prv", secure_mode=False)` и `sigma_model` из `common.plan_mlp_sigmas`.
3. **Ячейка 3 — Полная сетка обучения (100 запусков с авто-пропуском):**
   * 2 датасета $\times$ 5 сплитов $\times$ (`NP` + 3 $\varepsilon$ $\times$ 3 стратегии `no_calib`, `separate_split`, `reuse`). Пропускать существующие через `common.run_exists(run_id)`.
   * В конце вызвать `common.validate_runs("mlp")`.
4. **Ячейка 4 — Контрольный опыт «клиппинг без шума vs с шумом»:**
   * На `gmsc`, $\varepsilon = 1.0$, 5 сплитов: сравнить `NP`, `ablation_clip_only` (`max_grad_norm=1.0`, `noise_multiplier=0.0`) и `no_calib` при $\varepsilon = 1.0$.
   * Сохранить `results/tables/ablation_gmsc_eps1.csv` (средний логит отдельно для `y=1` и `y=0`, сдвиг относительно NP, ROC-AUC, PR-AUC, Brier, F1@0.5) и `results/figures/ablation_gmsc_eps1.png`.
5. **Ячейка 5 — Универсальная диагностика (`run_diagnosis(model_name)`):**
   * Принимает `"mlp"` или `"lr"`. Считает на `test`: `ROC-AUC`, `PR-AUC`, `Brier`, `REL`/`RES` (разложение Мерфи на 10 квантильных бинах), `F1@0.5`, линейный тренд `logit_DP = a * logit_NP + b`.
   * Строит и сохраняет `results/figures/paired_logits_{dataset}_{model}.png` (общий + крупный план $z \in [-4, 0]$ с линией $z = -2.3026$), `results/figures/reliability_{dataset}_{model}.png` и `results/tables/diagnosis_{model}.csv`.
   * Дописывает/обновляет файл `results/diagnosis_summary.json` (для каждого `(dataset, model, eps)` сохраняет `mean_slope_a`, `mean_intercept_b` и флаг `trigger_2param = abs(mean_slope_a - 1.0) > 0.15`).
6. **Ячейка 6 — Запуск диагностики:** сначала `run_diagnosis("mlp")`; после получения файлов от Автора 2 — `run_diagnosis("lr")`.

---

## 5. Структура ноутбука Автора 2 (`author2_lr_cal.ipynb`)

1. **Ячейка 1 — Настройка:** импорты, `import common`, опциональное монтирование Google Диска.
2. **Ячейка 2 — Полная сетка обучения LR (100 запусков с авто-пропуском):**
   * `NP`: `sklearn.linear_model.LogisticRegression(C=1.0, max_iter=1000, random_state=seed)`.
   * `DP`: `diffprivlib.models.LogisticRegression(epsilon=eps_model, data_norm=1.0, C=1.0, max_iter=1000, random_state=seed)`.
   * Логиты через `model.decision_function(X)`. Сохранять через `common.save_run`, пропускать существующие. В конце вызвать `common.validate_runs("lr")`.
3. **Ячейка 3 — Калибраторы (LR и MLP):**
   * Все логиты предварительно обрезаются в `[-6.0, 6.0]`.
   * **Для LR (Экспоненциальный механизм, $\varepsilon_{\text{cal}}$-DP):**
     * 1D сдвиг $b$: сетка `np.linspace(-3.0, 3.0, 61)`, $u(b) = -\sum \operatorname{softplus}((1 - 2y_i)(z_{c,i} + b))$, $\Delta u = \ln(1 + e^9) \approx 9.0001$, порог $z_{\text{th}} = \operatorname{logit}(1/11) - b$.
     * Контрольный 2D `(a, b)` (Правка 2): сетка `a` в `[0.4..2.0]` (шаг `0.1`) $\times$ `b` в `[-3..3]` (шаг `0.2`), $\Delta u_{2D} = \ln(1 + e^{15}) \approx 15.0$, порог $z_{\text{th}} = (\operatorname{logit}(1/11) - b) / a$.
   * **Для MLP (Opacus DP-SGD на замороженных логитах, Правка 1):**
     * 1D: `nn.Parameter(b=0)` (`z_c + b`); контрольный 2D: `a * z_c + b` (`a_safe = max(a, 0.1)`).
     * Обучение: `Adam(lr=0.05)`, `max_grad_norm=1.0`, `UniformWithReplacementSampler(q=0.05)`, ровно 50 шагов с `sigma_cal` из `.json`. В режиме `reuse` перепроверить суммарный бюджет в `PRVAccountant`.
4. **Ячейка 4 — Юнит-тест на синтетике:**
   * 10 000 строк (~7% дефолтов), искусственный сдвиг `-1.2`. Проверить, что оба калибратора восстанавливают $b \approx +1.2$ и снижают стоимость `10*FN + FP`.
5. **Ячейка 5 — Универсальная оценка стратегий (`run_evaluation(model_name)`):**
   * Принимает `"lr"` или `"mlp"`. На `test` для `no_calib` (порог $t_0 = 1/11$), `separate_split` (калибровка по `train_cal`) и `reuse` (калибровка по `train_full`) считает `F1@0.5`, `b_hat`, `FN`, `FP`, `Cost = 10*FN + FP`, `Brier_post`.
   * Сохраняет `results/tables/strategies_{model}.csv` (среднее $\pm$ std), `results/tables/paired_diffs_{model}.csv` (все 5 парных разностей `Cost(reuse) - Cost(separate_split)`).
   * Читает `results/diagnosis_summary.json` (если файл есть) и на `gmsc`, $\varepsilon = 1.0$ (плюс везде, где `trigger_2param == True`) запускает контрольное сравнение 1D `b` против 2D `(a, b)`, сохраняя `results/tables/control_2param_{model}.csv`.
6. **Ячейка 6 — Запуск оценки:** сначала `run_evaluation("lr")`; после получения файлов от Автора 1 — `run_evaluation("mlp")`.

---

## 6. Стартовые промпты для агентов

* **День 1 (один из авторов):**
  > Прочитай `SPEC.md`. Создай `.gitignore`, `requirements.txt` и `common.py` строго по разделу 3 (включая `prepare_all_data()`, `load_dataset()`, `plan_lr_eps()`, `plan_mlp_sigmas()`, `run_exists()`, `save_run()`, `load_run()`, `validate_runs()` и блок `if __name__ == "__main__":`, который создаёт `data/processed/` и прогоняет самотесты). Ноутбуки пока не создавай.

* **Автор 1 (прикрепить `SPEC.md` и готовый `common.py`):**
  > Прочитай `SPEC.md` и `common.py`. Создай ноутбук `author1_mlp.ipynb` строго по разделу 4 (не меняя `common.py`). Обязательно используй `common.run_exists` для пропуска уже посчитанных запусков. Сначала проверь на 1 сплите, затем прогони все 100 запусков и убедись, что `common.validate_runs("mlp")` проходит без ошибок.

* **Автор 2 (прикрепить `SPEC.md` и готовый `common.py`):**
  > Прочитай `SPEC.md` и `common.py`. Создай ноутбук `author2_lr_cal.ipynb` строго по разделу 5 (не меняя `common.py`). Обязательно используй `common.run_exists` для пропуска уже посчитанных запусков. Сначала проверь ячейку юнит-теста на синтетике, затем прогони все 100 запусков и убедись, что `common.validate_runs("lr")` проходит без ошибок.
