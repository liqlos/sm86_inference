# Одна RTX 3090 · Qwen4-35B-A3B

Лаборатория для измерения декодирования QEngine на GA102 (sm_86). Используется исходный чекпойнт KF4 / DenseINT8 со всеми выбранными моделью экспертами. Для каждого нового ядра проверяем побитовое совпадение FP32 с исходным ядром на одних входах.

На Home Lab рабочая копия находится в `~/Projects/homelab/ai/qengine/state/sm86_low_level`. Папка `build/` содержит изолированную копию исходников и продукты сборки. Её можно удалить после завершения запусков. Рабочую копию можно убрать после переноса результатов в основной проект на Mac.

Пиковая память отдельного микротеста down по nvidia-smi с интервалом 35 мс составила 622 МиБ в f78c2b638b40 и 606 МиБ под Nsight Compute в 55d509c27465. Для таких запусков в очереди используется `--shareable --vram 685M`. Прогон модели занимает карту целиком.

## Личные сессии

`build/` на Mac и Home Lab также содержит закрытые токены примеров и эталонные ответы для replay. По токенам можно восстановить текст. Не добавлять их в Git или вложения. Удалять вместе с остальными временными данными после завершения сравнений. В [журнале](docs/RESULTS.md) остаются агрегаты, правила отбора, идентификаторы запусков и обезличенные времена. В этой выборке используются два локальных дерева исходного кода. Для другого среза указать нужные корни и границу времени.

```bash
python session_traces.py --source "$PROJECT_ONE" --source "$PROJECT_TWO" --cutoff 1797980395128 --output build
```

Нужны Python 3.12, tokenizers 0.22.2, jinja2, локальные tokenizer.json и chat_template.jinja модели в build/tokenizer. Файлы создаются с закрытыми правами и не перезаписываются. На Home Lab в окружении одиночного прогона задаются QE_LIB, MODEL, PYTHONPATH на build/engine/server, FLASH_MAX_SEQS=1 и FLASH_KV_POOL_TOKENS по полю pool в примере. Контроль запускается с установленной библиотекой, кандидат с отдельной сборкой. Использовать внутри выделенной gpuq карты.

```bash
python session_replay.py build/session-245760.json --record build/native-245760.gold
python session_replay.py build/session-245760.json --arm "$ARM" --check build/native-245760.gold
```

## Исследование управляющих полей sm_86

Для [измерения приоритета](docs/RESULTS.md) собирать в корне лаборатории с CUDA 13.3. Сначала проверить дизассемблером, что адреса ещё соответствуют нужным инструкциям, затем с pyelftools создать варианты. Последнюю команду запускать в gpuq.

```bash
nvcc -arch=sm_86 -std=c++17 --cubin -DPROBE_KERNEL -O3 warp_timing.cu -o build/warp.cubin
nvcc -arch=sm_86 -std=c++17 -O3 warp_timing.cu -lcuda -o build/warp_timing
cuobjdump -sass build/warp.cubin
python warp_variants.py
build/warp_timing 31 build/warp-?.cubin
```

Второй тест использует pp_bench.cu с -DSM86_PP_TIMING и -lcuda. Для pp_sass извлечь cuobjdump -xelf all, скопировать cubin с sm86_rowp в build/row.cubin, проверить адреса и выполнить python row_variants.py. На GPU запускать REPS=31 build/pp_sass build/row-??.cubin. Для диапазона до 524 288 токенов дополнительно собрать с -DSM86_PP_LONG. Позиции PC для меток зависят от компилятора и конкретной сборки.

| Тест | Пик МиБ | Заявка gpuq МиБ | Источник |
|---|---:|---:|---|
| warp_timing, 7 cubin | 266 | 293 | aa7afbf6b6ea |
| pp_sass, 1 cubin | 852 | 938 | a71e7f2fdee0 |
| pp_sass, 11 cubin | 876 | 964 | 8efc7c8b2f89 |
| pp_long, 1 cubin | 1368 | 1505 | b390dc335b8a |
| idx_long_bench | 678 | 746 | 891d8388145e |
| pp_score_bench | 850 | 935 | d7fd52a79213 |
| pp_score_bench, NCU | 876 | 964 | a5a4dd11ef1c |
| pp_bench, -DSM86_PP_LONG, 3 стадии | 1366 | 1503 | d6edfbb16e09 |
| pp_hcd_bench | 760 | 836 | 9bcca4395be7 |
| pp_bench, пары E4M3 | 1884 | 2073 | bb4b9d67cef1 |
| pp_bench, пары E4M3 с NCU | 1910 | 2101 | 262599e87727 |
