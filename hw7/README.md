# HW7. Квантизация и дистилляция

[Отчет PDF](report.pdf), [текст отчета](report.md), [таблица результатов](results.csv).

Лучший ученик: Quality 59,55%, учитель: 57,55%, бейзлайн: 18,14%. Цель 90% Quality учителя выполнена. Все 12 наборов метрик проверены; результаты проверки - в `verification.json`.

Бейзлайн и ученик: Qwen3-1.7B. Учитель: Qwen3-32B, BF16. Меньшая модель ученика разрешена исходным заданием.

Исходный ноутбук сохранен без изменений в `original/`. Решение находится в `homework_compression_student.ipynb`. Длинные выводы в ноутбуке сокращены.

Все эксперименты используют только физическую GPU 0. На GPU 1 работают другие пользователи.

## Запуск

Команды для Linux из папки `hw7`. Сначала проверить доступность GPU 0 через `nvidia-smi`.

```bash
sudo docker build -t hw7 .
sudo docker run --rm -it --gpus device=0 --ipc=host --cpus 8 \
  -v "$PWD/..:/homework" -v hw7-hf-cache:/cache hw7 bash
python download_models.py
python check_implementations.py
bash run_all.sh
python audit_results.py
```

Скрипт последовательно выполняет baseline, quantization, teacher, student, запуская код из сдаваемого ноутбука. Завершенные этапы отмечаются в `logs/*.complete`. Для полного повторного эксперимента использовать отдельную копию папки без `artifacts_compression_hw/` и `logs/`: существующие результаты не перезаписываются автоматически.

Веса хранятся через Git LFS. После клонирования выполнить `git lfs pull`. Для пересчета готовых метрик достаточно обычного Python: `python audit_results.py`.

PDF и таблица CSV собираются командой `python make_report.py` из сохраненных метрик и `report_notes.json`. Для сборки PDF нужен пакет ReportLab 4.4.9. Полный список версий среды экспериментов сохранен в `environment.txt`.

## Методика

MASSIVE ru-RU, 256 фиксированных примеров dev, seed 42. Train используется для калибровки и ответов учителя; test не используется для выбора модели. Ревизии моделей закреплены в `model_revisions.json`, ревизия MASSIVE - в ноутбуке. Точные калибровочные токены сохранены в `artifacts_compression_hw/calibration/`.

Greedy decoding, thinking отключен, максимум 128 новых токенов, batch 2. Исходные функции разбора ответа и вычисления метрик сохранены. Valid JSON Rate учитывает требования исходного парсера к схеме и допустимым меткам. Ошибочные ответы не исправляются.

В `generate` явно передаются `use_model_defaults=False` и `do_sample=False`: иначе Transformers 4.55.2 включает sampling из настроек Qwen. Первичные замеры с этой подменой исключены из сдачи и итоговых таблиц. Итоговая оценка повторена для всех экспериментальных чекпоинтов с исправленным greedy-режимом.

AWQ MASSIVE и WikiText используют по 128 блоков длиной 1024 токена. Сравнение включает различие домена, языка и формата: MASSIVE содержит промпт и gold, WikiText - обычный английский текст. GPTQ: group size 128, 32 и вариант с первым/последним блоком в BF16. SmoothQuant: W8A8, smoothing_strength 0.5 и 0.8. Размер чекпоинта учитывает только safetensors; lm_head и embedding остаются в BF16. Исходный оценщик распаковывает веса: измеряется качество, а не ускорение INT4/INT8-инференса.

Hard-label SFT использует только ответы Qwen3-32B: первые 128 или все 1024 примера одного случайного набора train. Каждый запуск начинается с исходного бейзлайна. Три эпохи, learning rate 2e-5 или 5e-5, effective batch 16. Промпт и padding исключены из loss. Лучшая модель выбирается по Quality на dev и сохраняется в `student_sft`.

Чекпоинты, ответы и метрики - в `artifacts_compression_hw/`. Код конфигураций - `quantization.py`. Неудачный асимметричный AWQ описан в `failed_experiments.json`; качество для него не заявляется.

Для INT8 добавлена небольшая обертка загрузчика: параметры замораживаются перед загрузкой целочисленных весов. Это обходит ошибку `requires_grad` в Transformers 4.55.2. Исходные распаковка, генерация и метрики не изменены. Обертка действует только внутри оценки квантизированного чекпоинта.

## Источники

- [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive)
- [LLM Compressor 0.8.1, AWQ](https://github.com/vllm-project/llm-compressor/tree/0.8.1/examples/awq)
- [LLM Compressor 0.8.1, W8A8](https://github.com/vllm-project/llm-compressor/tree/0.8.1/examples/quantization_w8a8_int8)

## Чекпоинты для сдачи

По уточнению преподавателя оставлен один INT4-чекпоинт: `artifacts_compression_hw/quantized/gptq_g32`.

GPTQ W4A16, symmetric=true, group_size=32. Калибровка: MASSIVE train, 128 блоков по 1024 токена, seed=42. Embedding и lm_head остаются BF16.

На 256 примерах dev: Quality 18,26%, Intent Accuracy 23,44%, Slot Micro F1 13,08%, Frame Exact Match 3,52%, Valid JSON Rate 45,70%. Точные значения и ответы - в `evaluations/gptq_g32.json` и `.jsonl`.

Также сохранены лучший ученик `student_sft`, ответы учителя и результаты всех 12 оценок. Веса занимают суммарно 5,10 GiB и хранятся в Git LFS. Остальные чекпоинты, кеш бейзлайна и промежуточные журналы исключены из сдачи. Все конфигурации воспроизводятся ноутбуком. `student_manifest.json` содержит SHA256 итогового ученика, проверенного на совпадение с лучшим запуском.
