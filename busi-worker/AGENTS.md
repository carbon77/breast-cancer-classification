# Воркер инференса

- Точка входа находится в `src/busi_worker/app.py`. При изменении обработки заданий проверяйте выбор модели в начале задания, сохранение итога и повторную доставку по контракту из [busi-api/README.md](../busi-api/README.md).
- Согласуйте изменения препроцессинга, порядка классов, входов, выходов и версии модели с ONNX-экспортом и конфигурацией Triton. Проверяйте обычный прогноз и прогноз с тепловой картой. Baseline CNN и ResNet-18 используют Grad-CAM, ViT Tiny использует Attention Rollout.
- В Compose инференс выполняет Triton. Тесты используют ONNX Runtime и синтетическую CPU-фикстуру из [tests/fixtures/README.md](../tests/fixtures/README.md).
- Для изменения контракта модели начните с `tests/test_model_contract.py`, `tests/test_preprocessing.py`, `tests/test_postprocessing.py` и `tests/test_heatmap.py`. Для сквозного пути добавьте `tests/test_serving.py`.
