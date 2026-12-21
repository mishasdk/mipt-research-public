# Устойчивость цифровых водяных знаков

В [пилотном эксперименте](experiments/01-pilot-vae-lbs/experiment.ipynb) проверяем, помогает ли смешивание объекта и фона в латентном пространстве (LBS) прочитать 32-битный водяной знак после генеративной замены фона. Сравниваем два режима дообучения Watermark Anything (WAM) — VAE и VAE + LBS.

[Манифест COCO 2017](experiments/01-pilot-vae-lbs/manifest.csv) фиксирует 2 000 снимков для обучения, 200 для валидации и 200 для теста. Изображения, веса моделей и каталоги запусков в репозиторий не входят.

## Подготовка

В корне проекта выполните команды ниже. Для загрузки COCO нужны DVC, `aria2c` и `unzip`. Если данные уже есть, пропустите первую команду и укажите в `WAM_COCO` каталог с `train2017`, `val2017` и `annotations`.

```bash
dvc repro extract_train extract_val extract_annotations
EXP=experiments/01-pilot-vae-lbs
python3.12 -m venv "$EXP/.venv"
source "$EXP/.venv/bin/activate"
python -m pip install -r "$EXP/requirements.txt" -e ./src
cd "$EXP"
```

Перед запуском Jupyter задайте абсолютные пути в переменных окружения.

- `WAM_META` — чистая Git-копия [Watermark Anything](https://github.com/facebookresearch/watermark-anything/tree/2c08af04d037d5667c02f6ddebbda9ff04581c3e).
- `WAM_WEIGHTS` — файл `wam_mit.pth`.
- `WAM_VAE` — каталог [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) с конфигурацией и весами safetensors.
- `WAM_EDITOR` — для оценки нужен каталог [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/tree/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb) с весами FP16. Имя каталога должно совпадать с хешем ревизии.

## Запуск

Выполните `jupyter lab experiment.ipynb` из каталога эксперимента и запустите ячейки по порядку в ядре его `.venv`. По умолчанию `PILOT_MODE=check` выполняет по два шага в каждой ветке.

Для обучения и оценки задайте `PILOT_MODE=pilot` до запуска Jupyter. Нужна GPU с CUDA и BF16. Этот режим выполняет по 15 000 шагов и сохраняет результаты в `runs/`. Продолжения до 30 000 шагов и анализ истории в конце ноутбука привязаны к исходным запускам и требуют их файлов.
