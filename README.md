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
  - Постоянный `ThreadPool` (без накладных расходов fork/join OpenMP).
  - Специализированные 4-рядные ядра `SDOT` (`vdotq_s32`) для Q2 (без shuffle благодаря deinterleaved квантованию активаций) и Q8 (через `XOR 0x80` с точным алгебраическим вынесением смещения).
  - Опциональные `I8MM` (`vmmlaq_s32`) 2×2 микро-ядра для пакетного prefill (`src/cpu_i8mm.cpp`).
  - Кэширование 1D-векторов, предрасчёт RoPE `cos/sin`, FP16 KV-cache (двойная экономия памяти и ПСП), оптимизация Gated DeltaNet с дедупликацией Q/K-норм.
  - LRU-кэш PLE-строк (4096 записей) и периодический `madvise(MADV_DONTNEED)` — таблица PLE остаётся на накопителе.
- **Vulkan Compute (без root, Adreno 750):**
  - Шейдеры `q8_matvec`, `q2_matvec`, `q8_gemm`, `q2_gemm`, `fused_ops` (строго Vulkan 1.0 / GLSL 450).
  - 4 строки на workgroup с общим чтением активаций `x`, 2D grid (нет лимита 65535 строк — работает даже для `lm_head` 248320×2048).
  - Slab-аллокатор весов (1 descriptor set на slab до 128 МиБ, автоматическое разбиение больших матриц), компактная упаковка BF16 `scale+bias` в 1 `uint32`.
  - Двойная буферизация командных буферов с `VkFence` (без `vkQueueWaitIdle` на каждый слой).
  - Асинхронное перекрытие CPU/GPU: `in_proj_qkv + in_proj_z` на GPU параллельно с `in_proj_a + in_proj_b` на CPU; `shared_expert` (gate+up → fused `silu_mul` → down в одном command buffer) на GPU параллельно с маршрутизируемыми Q2-экспертами на CPU.
  - LRU-кэш Q2-экспертов в общей памяти GPU.
- **Пакетный prefill (`sq_prefill`):** обработка чанками, GEMM-проекции, группировка токенов по ID эксперта MoE.
- **Автотюнер (`~/.dearqwen/tuning.json`):** сравнение конфигураций (потоки CPU и уровни выгрузки Vulkan 0..3) по реальному end-to-end prefill+decode с учётом бюджета ОЗУ (`MemAvailable` − 3,5 ГиБ).
- **Мониторинг и OpenCode API:**
  - `/health` возвращает ОЗУ, `VmRSS`, максимальную температуру thermal zone, флаг троттлинга, кэш-рейт Q2/PLE и последние скорости prefill/decode.
  - Совместимость с OpenCode: `dearqwen-qwen4` и `dearqwen/dearqwen-qwen4`, SSE streaming (немедленный вывод текста с holdback-буфером для `<tool_call`), `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream_options.include_usage`.
- **Расширяемость:** `parse_model_spec()` и движок поддерживают произвольное размещение PLE, `hc_count=1` и плотные MLP для будущей поддержки Inkling 2 Mini.

## Полезные команды

```bash
# Диагностика CPU ISA, ОЗУ, температур, Vulkan, OpenCL и QNN/HTP без root
python probe.py

# Сравнение бэкендов и пересчёт автотюнинга
python server.py bench --backend cpu
python server.py bench --backend auto --retune
python server.py bench --backend auto --prompt-tokens 128

# Запуск сервера для OpenCode по Wi-Fi
python server.py key
python server.py config --host 192.168.1.50 --ctx 4096
python server.py serve --host 192.168.1.50 --ctx 4096
```

## QNN / Hexagon NPU без root

На Android 17 без root прямой доступ к Hexagon через QNN/HTP обычно ограничен SELinux-политиками и linker namespace для `/vendor/lib64/libQnnHtp*.so` и `/dev/fastrpc-cdsp`. Команда `python probe.py` проверяет наличие и права доступа к `/dev/fastrpc-cdsp`, а также пользовательскую папку `~/.dearqwen/qnn/`.

## Разработка и тесты

```bash
make test
```
