# Одна RTX 3090 · Qwen4-35B-A3B

[Измерения OpenCode через основной брокер с MTP и без него](docs/OPENCODE-MTP.md).

[QEngine 2.7.1 на RTX 3090](docs/QENGINE-271.md) — сборка, проверка и измерения на актуальной для опыта версии. Для неё использовать build271.sh и replay271.sh.

[Исследование на 2.4.0 и рейтинг изменений](docs/FINDINGS.md). Команды демо и сборки ниже относятся к 2.4.0.

Здесь оптимизируем обработку контекста и генерацию QEngine под GA102, sm_86. Исходные KF4 / DenseINT8 и все выбранные моделью эксперты сохраняются. Пользовательский режим — один запрос, одна карта, greedy, K=0, без DFlash, MTP, поиска совпадений и исполнения инструментов. Служба Home Lab с двумя GPU остаётся отдельной.

## Попробовать на Mac

В этой папке выполнить `./try.sh`, дождаться сообщения о готовности и открыть [чат](http://127.0.0.1:18386/). Нужны доступ по SSH к homelab и подготовленный каталог на Home Lab. Скрипт берёт GPU 1 через gpuq и связывает два локальных порта через SSH. Лимит задания три часа, после часа без нового запроса карта освобождается. Скрипт выводит команду остановки. После обрыва туннеля использовать `./try.sh ИДЕНТИФИКАТОР_ЗАДАНИЯ`. Чтобы отправить длинный пример, выбрать текстовый файл. История во вкладке, текст запросов не пишется в лог чата.

В режиме «Сравнить ядра» оба варианта запускаются на одних загруженных весах после прогрева. Для каждой попытки кеш диалога обнуляется, ID проверяются до вывода процентов. Время включает prefill, генерацию и освобождение слота. Во внешнее время ожидания дополнительно входят разбор запроса, токенизация и сеть. На коротких ответах существенны затраты запуска. «Штатные ядра» используют ту же оптимизированную раскладку памяти. Для сравнения с оригинальной библиотекой предназначен отдельный запуск baseline.

[Журнал с измерениями](docs/RESULTS.md) отделяет эффект ядер от размещения весов между RAM и VRAM. На большой загрузке результат существенно зависит от ширины PCIe и числа групп в RAM. Нельзя переносить лучший процент на любую сессию. Проценты скорости считаются по отношению времени базы ко времени кандидата минус единица. Файлы в docs содержат обезличенные времена и счётчики для повторной проверки.

## Сборка и запуск на Home Lab

Рабочий каталог `~/Projects/homelab/ai/qengine/state/sm86_low_level`. Собираются CMake/Ninja, CUDA 13.3, C++20 и исходники QEngine из локального Git по хешу в [build.sh](build.sh). `./build.sh` собирает патч в build, `./build.sh reference` — исходный движок в build/reference, `./build.sh kf` — экспериментальную перестановку KF4 при загрузке в build/kf. Для сверки полной строки добавить к обеим сборкам `AUDIT_HEAD=1`. Подробности проверки в [head_audit.patch](head_audit.patch). Библиотеки для сравнения и демо фиксируются отдельными именами в build, в том числе v40.so для чата и installed.so из образа qengine:w64-240-p17. Python и путь к весам можно переопределить через PYTHON и MODEL.

Все запуски на GPU проходят через очередь. Пример команды в каталоге `~/Projects/homelab/ai/qengine` с открытым текстом для пробного запроса. Команда очереди сохраняется на машине. Закрытые данные передавать через файл с ограниченными правами.

```bash
~/.local/bin/gpuq submit --class normal --cards 1 --max 5m --hold 0 --project sm86_low_level --name sm86-prompt -- \
    'cd state/sm86_low_level && echo "Объясни работу L2" | QE_LIB=build/v40.so ./run.sh prompt --max-tokens 256'
```

После завершения работ и переноса нужных результатов на Mac можно архивировать рабочую копию на Home Lab. Каталог build содержит воспроизводимые сборки и приватные данные для сверки. Не удалять используемые библиотеку демо и эталонные ответы во время экспериментов.

Пиковая память отдельного микротеста down по nvidia-smi с интервалом 35 мс составила 622 МиБ в f78c2b638b40 и 606 МиБ под Nsight Compute в 55d509c27465. Для таких запусков в очереди используется `--shareable --vram 685M`. Прогон модели занимает карту целиком.

## Личные сессии

`build/` на Mac и Home Lab также содержит закрытые токены примеров и эталонные ответы для replay. По токенам можно восстановить текст. Не добавлять их в Git или вложения. Удалять вместе с остальными временными данными после завершения сравнений. В [журнале](docs/RESULTS.md) остаются агрегаты, правила отбора, идентификаторы запусков и обезличенные времена. В этой выборке используются два локальных дерева исходного кода. Для другого среза указать нужные корни и границу времени.

```bash
python session_traces.py --source "$PROJECT_ONE" --source "$PROJECT_TWO" --cutoff 1797980395128 --output build
```

Для подготовки окон нужны Python 3.12 с tokenizers 0.22.2, jinja2 и локальные tokenizer.json и chat_template.jinja в build/tokenizer. Файлы создаются с закрытыми правами и не перезаписываются. Для фиксированной истории из 32 ходов использовать `--turns 32 --history --target 406122 475136` и вход build/history-406122.json. Для этого режима задавать одинаковый бюджет FLASH_KV_ARCHIVE_GB=6 на обеих сторонах. Генерируются ответы Qwen, а перед следующим ходом подставляется ранее записанная история. Обычный replay добавляет сгенерированный ответ. В обоих режимах результаты инструментов взяты из записи.

Пример внутри одного задания gpuq из каталога лаборатории. Это последовательные процессы на одной физической карте. При повторе взять новое имя для закрытого эталона.

```bash
export FLASH_GRAPH_MB=96
./run.sh baseline build/session-245760.json --record build/reference-245760.gold
QE_LIB=build/v40.so ./run.sh replay build/session-245760.json --check build/reference-245760.gold
QE_LIB=build/v40.so ./run.sh replay build/session-245760.json --check build/reference-245760.gold --pair
```

Для профиля шины использовать `python3 pcie.py record build/samples.csv ./run.sh replay ...` с экспортом `SM86_SAMPLE=1`. Сохранить из лога только JSON строк SESSION без префикса, затем вызвать `python3 pcie.py report build/samples.csv build/times.jsonl`. В ABBA номера блоков 0 и 3 обозначают штатные ядра, 1 и 2 — выбранный вариант.

```bash
python3 compare_replay.py docs/pcie0-413k-pair.jsonl docs/pcie0-413k-pair.jsonl --base-block 0 --block 1
python3 compare_replay.py docs/history-410k-native.jsonl docs/history-410k-v40.jsonl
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
| pp_rows_bench, обход CTA | 746 | 821 | ced20805688a |
| pp_rows_bench, обход CTA с NCU | 772 | 850 | 04d159a317a1 |
| moe_bench, KF4 LUT | 556 | 612 | 70db6f4ecd3f |
| moe_bench, KF4 LUT с NCU | 624 | 687 | dde192c3d925 |
| archive_bench, 1 ГиБ в RAM | 320 | 352 | ecfae9755399 |
| w8_bench, три размера × 16 матриц, -DSM86_ONE_W8 | 730 | 803 | 614b5db8a25f |
| w8_bench, с NCU, 192 запуска, --cudart shared | 1984 | 2183 | 7346a3feb3e5 |
| hc_bench, 24 слоя | 410 | 451 | 40c6fe9f9f87 |
| hc_bench с NCU, -DSM86_HC_STANDALONE --cudart shared | 598 | 658 | 7a062f003345 |
| bank_timing, 20 cubin | 262 | 289 | 436afa5f2947 |
| bank_timing, один cubin с NCU | 352 | 388 | 3cea372043a6 |
| hc_bench, три формата INT8 на 24 слоя | 694 | 764 | b6e9fa48f6bf |
| hc_bench, три формата INT8 с NCU | 1084 | 1193 | 5832f5d27843 |
| pp_gate_bench, малые группы | 658 | 724 | 4eb7c40f155d |
| pp_gate_bench, малые группы с NCU | 1062 | 1169 | 36903b4f5da6 |
| pp_bench, длинные строки и политики L2 с NCU | 2464 | 2711 | adc4facb5723 |
| idx_long_bench, чтение четырёх слов | 676 | 744 | 079d51cd4d70 |
| idx_long_bench, четыре слова с NCU | 1182 | 1301 | e1b033440b77 |
| pp_gdn_bench, подготовка DeltaNet | 768 | 845 | da0203e9c253 |
| pp_gdn_bench с NCU | 1308 | 1439 | d71c512d272f |
| moe_bench, перекрытие двух частей | 562 | 619 | 9456a698fce3 |
| pp_bench, полное окно и пары E4M3 с NCU | 3494 | 3844 | 3399a67b9a3d |
| qsa_bench, 8 строк, memcheck | 372 | 410 | 764fe36a36d2 |
| qsa_decode_bench, 524 288 позиций с NCU | 1390 | 1529 | e2fd820a51e3 |
| qsa_decode_bench, 17 SASS вариантов | 822 | 905 | 9e24bc8d9c1a |
| qsa_decode_bench, пары E4M3 | 1334 | 1468 | 2fcea44bfbb1 |
| qsa_decode_bench, пары E4M3 с NCU | 2414 | 2656 | 15fd96197122 |
| head_bench, 870 фактических строк | 1168 | 1285 | 9e4234f19c6d |
| head_bench с NCU | 430 | 473 | 8e65f3b086cb |
| pp_driver, 16 cubin sm86_rowp_retain | 1366 | 1503 | d118e0f44221 |
| pp_driver, sm86_rowp_retain с NCU | 2470 | 2717 | 3922f05f68a6 |

Для проверки портов регистров собрать bank_timing.cu теми же двумя командами nvcc, что для warp_timing.cu, заменив warp на bank в именах. Проверить интервал 0x2a0…0x490 в build/bank.cubin, выполнить python bank_variants.py с pyelftools, на карте запустить `build/bank_timing 21 build/bank-*-*.cubin`. Для разбора модели сохранить `cuobjdump -arch sm_86 -sass build/v49.so` в build/v49.sass и выполнить `python3 ffma_spans.py build/v49.sass` с cu++filt в PATH.
