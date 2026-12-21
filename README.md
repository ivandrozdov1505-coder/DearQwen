# DearQwen

Экспериментальный текстовый движок на собственном C++20-ядре с Vulkan Compute для Termux, ARM64 и Snapdragon 8 Gen 3 (Adreno 750, 16 ГБ ОЗУ) без root. Готовых движков инференса (llama.cpp, GGML, MNN, ONNX Runtime) нет.

## Быстрое обновление и запуск в Termux (без повторной загрузки модели)

```bash
cd ~/DearQwen && git pull --ff-only && bash vulkan.sh
```

Команда обновляет код, ставит заголовки/загрузчик Vulkan и компиляторы шейдеров (`libc++`, `vulkan-headers`, `vulkan-loader-android`, `glslang`, `shaderc`), собирает **5 Vulkan 1.0 compute-шейдеров** (Q8 matvec, Q2 matvec, Q8 GEMM, Q2 GEMM, fused `silu_mul`), прогоняет валидацию и микротесты на устройстве (`tests/check_vk`), атомарно обновляет `libdearqwen.so` и запускает `python server.py bench --backend auto --retune`.

## Основные оптимизации

- **CPU-ядро (C++20, без сторонних движков):**
  - Автоматическое определение расширений ARM64 (`NEON`, `FP16`, `DOTPROD`/`SDOT`, `I8MM`, `BF16`) через `getauxval`.
  - Постоянный адаптивный spin-wait `ThreadPool` (без накладных расходов fork/join OpenMP, `DEARQWEN_SPIN_ITERS=6000`, packed 48+16-bit `wake_state_` без lost wakeup) с привязкой к производительным ядрам (`cpu7` 3.30 ГГц + `cpu2-6` 2.96–3.15 ГГц — без A520, которые вдвое снижают ПСП и ломают `drec`).
  - Специализированные 4-рядные ядра `SDOT` (`vdotq_s32`) для Q2 и Q8 с 4-рядным ILP-конвейером, `vpaddq_s32` 4-рядным аккумулятором и объединённым `run_multi_sdot_prequant` (один барьер на соседние проекции), а также NEON-квантизация `quantize_input()` (`vcvtnq_s32_f32` + `vld4q_s8`).
  - Опциональные `I8MM` (`vmmlaq_s32`) 2×2 микро-ядра для пакетного prefill (`src/cpu_i8mm.cpp`, `prefillChunk=64`).
  - Кэширование 1D-векторов, предрасчёт RoPE `cos/sin`, оптимизация Gated DeltaNet с дедупликацией Q/K-норм.
  - Масштабирование длинного контекста (`src/attention_opt.hpp`): предвыделенный head-major FP16 KV-кэш `[kv_head][max_ctx][head_dim]` (без реаллокаций), tiled GQA online-softmax (обработка всех query-голов на KV-голову за один проход, 8× меньше чтений KV из ОЗУ) и параллельный zero-alloc QSA-отбор ключей.
  - Zero-allocation горячие пути, векторизованные NEON-активации (`fast_sigmoid_f32x4`, `fast_silu_inplace`, `fast_silu_mul_inplace`, `fast_sigmoid_mul_inplace`, `axpy_f32`), численно безопасные `sigmoid`/`silu`/`softmax`, LRU-кэш PLE-строк (**32768** записей, `advise_dontneed` только при `MemAvailable < 3072 МиБ`, параллельный pre-pass `MADV_WILLNEED`), последовательный fused `mix_into()` (без 512 КБ stride ping-pong), прогрев плотных Q8-весов (`warm_dense_weights()`) и перекрытие `madvise(MADV_WILLNEED)` (веса+`scale`+`bias`) с `shared_expert` в MoE (плюс опциональный `DEARQWEN_MOE_2WAVE=1` для 18-задачного 2-wave режима).
- **Vulkan Compute (без root, Adreno 750):**
  - Шейдеры `q8_matvec`, `q2_matvec`, `q8_gemm`, `q2_gemm`, `fused_ops` (строго Vulkan 1.0 / GLSL 450).
  - 4 строки на workgroup с общим чтением активаций `x`, 2D grid (нет лимита 65535 строк — работает даже для `lm_head` 248320×2048), разбиение чанков до 16384 строк для защиты от GPU watchdog.
  - Slab-аллокатор весов (1 descriptor set на slab до 128 МиБ, автоматическое разбиение больших матриц), компактная упаковка BF16 `scale+bias` в 1 `uint32`.
  - Двойная буферизация командных буферов с `VkFence` (без `vkQueueWaitIdle` на каждый слой).
  - Асинхронное перекрытие CPU/GPU: `in_proj_qkv + in_proj_z` на GPU параллельно с `in_proj_a + in_proj_b` на CPU; `shared_expert` (gate+up → fused `silu_mul` → down в одном command buffer) на GPU параллельно с маршрутизируемыми Q2-экспертами на CPU.
  - Fused Hyper-Connection mix на GPU (`submit_hc_mix_async`): `down` (+ опционально `inject`) → `fused_ops` → `up` в одном сабмите (240 → 80 GPU-сабмитов на токен).
  - 2-hit фильтр допуска по частоте обращений в LRU-кэше Q2-экспертов (защита от вымывания кэша редкими экспертами).
- **Пакетный prefill (`sq_prefill`), чекпоинтинг и защита от нехватки ОЗУ:**
  - Обработка чанками, GEMM-проекции, группировка токенов по ID эксперта MoE.
  - Автоматический prefix checkpointing (`sq_snapshot` / `sq_restore`): мгновенный откат к стабильному префиксу (system/tools или конец промпта) вместо полного сброса KV+DeltaNet; атомарное восстановление сессии при обрыве клиента.
  - Освобождение памяти (`sq_relieve_memory` + автопроверка каждые 64 токена при `MemAvailable` < 1536 МиБ): тримминг кэшей Q2-экспертов и PLE с `MADV_DONTNEED`.
- **Автотюнер (`~/.dearqwen/tuning.json`):** сравнение конфигураций (потоки CPU и уровни выгрузки Vulkan 0..4, где tier 1 = только `lm_head`, без вымывания mmap при пробах) по реальному end-to-end prefill+decode с учётом бюджета ОЗУ (`MemAvailable` − 3,5 ГиБ).
- **Мониторинг и OpenCode API:**
  - `/health` возвращает ОЗУ, `VmRSS`, максимальную температуру thermal zone, флаг троттлинга, кэш-рейт Q2/PLE, последние скорости prefill/decode, а также `kv_cache_mb`, `snapshot_pos`, `mem_pressure_events` и `gpu_hc_fused`.
  - Совместимость с OpenCode и строгая валидация запросов (HTTP 400 для `NaN`/`Inf`, некорректных `max_tokens`, переполнения контекста и битых `messages`): `dearqwen-qwen4` и `dearqwen/dearqwen-qwen4`, SSE streaming (немедленный вывод текста с holdback-буфером для `<tool_call`), `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream_options.include_usage`.
- **Расширяемость:** `parse_model_spec()` и движок поддерживают произвольное размещение PLE, `hc_count=1`, плотные MLP и архитектуру **Inkling 2 Mini** (`inkling2_loop`, NVFP4 group-16 + Affine Q4 group-64, looped message-passing layers, static/dynamic sconv, relative position bias, sink, SiTU-GLU MoE).

## Inkling 2 Mini

Поддержка `lmstudio-community/Inkling-2-Mini-MLX-4bit` (и раскладки `mlx-community/Inkling-2-Mini-4bit` / HF) в отдельной папке `~/.dearqwen/inkling2-mini` без перезаписи `~/.dearqwen/model`:

```bash
# Загрузка весов и токенизатора с проверкой SHA-256 и докачкой
python download.py --model inkling2

# Бенчмарк
python server.py bench --dir ~/.dearqwen/inkling2-mini

# Конфиг OpenCode (идентификатор модели: dearqwen-inkling2-mini) и запуск сервера
python server.py config --dir ~/.dearqwen/inkling2-mini --host 192.168.1.50 --ctx 4096
python server.py serve --dir ~/.dearqwen/inkling2-mini --host 192.168.1.50 --ctx 4096
```

## Результаты измерений на Lenovo TB321FU (Snapdragon 8 Gen 3, Adreno 750, Android 17, 16 ГБ ОЗУ, без root)

Модель: `AtomicChat/Qwen4-35B-A3B` (4 шард-файла, ~19 ГБ на UFS). Сборка Clang 21.1.8 (`-Wall -Wextra`) и `glslc 2026.5` — **0 предупреждений, 0 ошибок**; ARM64 `math-test` PASS, `python3 -m unittest discover -s tests -v` **13/13 PASS**, Vulkan `check_vk` **8/8 PASS** на Adreno 750.

| Этап | Prefill 29t | Prefill 128–1024t | Warm Decode | Шаг (ms) | First Step | RSS / Доступно ОЗУ |
|---|---|---|---|---|---|---|
| Итерация 1 (baseline, 4T без pinning) | 5.37–5.84 tok/s | 10.33 tok/s (128t) | 4.71–5.08 tok/s | ~195 | 0.85 s | 6.1 / 8.9 ГиБ |
| Итерация 2 (`cpu7 + cpu2-6`, `chunk=64`) | 19.94–20.35 tok/s | 15.51 tok/s (128t) | 8.95–9.25 tok/s | 107–112 | — | 6.3 / 9.0 ГиБ |
| Итерация 3 (параллельный `moe()` по экспертам) | 30.13 tok/s | 19.22 (128t) / 21.53 (512t) | **11.13 tok/s** (5T) | **88.9–91.1** | **0.19 s** | 6.3 / 9.1 ГиБ |
| Итерация 4 (`advise_willneed`, ILP, `fast_sigmoid_f32`) | 30.74 tok/s (6T) | 24.40 tok/s (1024t) | 10.98 tok/s (6T) | 90.0–92.4 | 0.19 s | 6.2–8.6 / 9.1–9.9 ГиБ |
| Итерация 5 (spin-wait, NEON `quantize`/`vpaddq`, 2-wave MoE, fused HC) | 29.75 (5T) / 30.75 (6T) | 24.79 tok/s (1024t) | **11.19 avg / 11.27 med** (5T cache HIT), 10.07/10.32 (48t проза T5) | 88.0–96.7 (пик **11.52 tok/s**) | 0.19 s | 6.3–8.9 / 9.2–9.8 ГиБ |
| **Итерация 6** (`PleCache` 32K, sequential HC, MoE overlap + readahead) | **28.69–32.75 tok/s** (6T) | **26.69 tok/s** (1024t) | **10.36 avg / 10.70 med** (48t проза T6) | **93.3 med** (пик **11.31**; 11.48 `2WAVE`) | 0.19 s | 6.0–8.6 / **9.3–9.9 ГиБ** |

- **Длинный контекст (35B, live TB321FU, Итерация 6):** `p=512` — prefill `22.55 tok/s`, decode `6.41 tok/s` avg (`10.41` пик, `acore=1.6 ms`); `p=1024` — prefill **`26.69 tok/s`** (`38.37 s`), decode **`6.71 tok/s`** avg / `7.01` med (**`11.00`** пик, `acore=2.4 ms`, **`ple=1.0 ms`** против `8.6 ms` в Итерации 5, промахов PLE `944 → 744` / −21.2%, `9.7–9.9 ГиБ` ОЗУ свободно).
- **Spin-wait A/B (`T6`, 48t проза, тёплый кэш):** `DEARQWEN_SPIN_ITERS=6000` — **`10.36 avg / 10.70 med tok/s`** (`93.3 ms` med) против `0` (`10.12 avg / 10.43 med`, `95.8 ms`) и `1000` (`9.80 avg / 10.34 med`, `96.7 ms`).
- **MoE A/B (`T6`, 48t проза, `SPIN=6000`):** overlap-путь по умолчанию (`advise_willneed` → `shared_expert` → 1 поток/эксперт) — **`10.36 avg / 10.70 med`** (`sh+rtd=18.6 ms`, `hc=13.4 ms`); `DEARQWEN_MOE_2WAVE=1` — prefill **`32.75 tok/s`** и пик **`11.48 tok/s`** (но чувствительнее к IO-ряби: `8.70 avg` на том же прогоне).
- **Микробенч attention+QSA (`tests/bench_context`, 8T ARM64):** `64: 55.1 us | 512: 277.6 us | 2048: 519.8 us | 4096: 765.9 us | 8192: 507.0 us | 16384: 473.2 us` — отношение `16K / 2K` = **0.91×** (`GQA max RMS = 2.19e-08`, QSA точное совпадение индексов).
- **Потолок ПСП LPDDR5X (`bw_bench`):** `5T: 47.69 GB/s` (6T `47.23 GB/s`, 7T `30.30 GB/s`, 8T `24.14 GB/s`); `lm_head` Q8 (`248320×2048`): CPU `6T` `13.03 ms` (`43.91 GB/s`), Vulkan Adreno 750 `12.37 ms` (`46.25 GB/s`).

## Полезные команды

```bash
# Диагностика CPU ISA, ОЗУ, температур, Vulkan, OpenCL и QNN/HTP без root
python probe.py

# Сравнение бэкендов, прозы и длинного контекста (с выводом avg/median/min tok/s без EOS)
python server.py bench --backend cpu
python server.py bench --backend auto --retune
python server.py bench --backend cpu --threads 6 --prompt "Explain clearly how Snapdragon 8 Gen 3 executes quantized neural networks efficiently." --decode-tokens 48
python server.py bench --backend auto --prompt-tokens 128 --decode-tokens 32

# Запуск сервера для OpenCode по Wi-Fi
python server.py key
python server.py config --host 192.168.1.50 --ctx 4096
python server.py serve --host 192.168.1.50 --ctx 4096
```

### Переменные окружения для тюнинга CPU

- `DEARQWEN_SPIN_ITERS` (по умолчанию `6000`) — число итераций spin-wait в `ThreadPool` перед сном на `cv` (`0` выключает spin-wait).
- `DEARQWEN_MOE_2WAVE=1` — включает 18-задачный 2-wave объединённый MoE (`shared_expert` + 8 экспертов) вместо overlap-режима по умолчанию.
- `DEARQWEN_NO_WARM=1` — отключает прогрев плотных Q8-весов (`warm_dense_weights()`) при старте на CPU.
- `DEARQWEN_NO_PIN=1` — отключает привязку потоков к быстрым ядрам.
- `DEARQWEN_PROFILE=1` — печатает поэтапную разбивку времени `step`/`prefill`.
- `DEARQWEN_PREFILL_CHUNK` (`1..64`, по умолчанию `64`) — размер чанка в `sq_prefill`.

## QNN / Hexagon NPU без root

На Lenovo TB321FU (Android 17, без root) прямой доступ к Hexagon через QNN/HTP заблокирован системой: `/dev/fastrpc*` отсутствует, `/dev/adsprpc-smd` доступен только для чтения (`system:system`, `0664`), а `/vendor/lib64/libQnnHtp*.so` (V68/V69/V73/V75) и `libQnn*.so` возвращают `Permission denied`. При этом `/vendor/lib64/libOpenCL*.so` и `/dev/kgsl-3d0` (Vulkan 1.3 Compute на Adreno 750) доступны из Termux без root. Команда `python probe.py` автоматически проверяет эти ограничения.

## Разработка и тесты

```bash
make test
```
