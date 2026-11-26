# API инференса

В [02_train_colab.ipynb](../notebooks/02_train_colab.ipynb) выберите `mode=export`, `export_kind=inference` и источник. `selected` берёт итоговую модель из `report`. `run` берёт модель и seed завершённого запуска и помечает манифест как кандидат.

Распакуйте скачанный ZIP в `artifacts/local-inference/`. Из архива получится `serving/config.json` и папка `serving/models/<model_version>/` с ONNX и манифестом. Сохраните эту структуру путей.

Архив `busi-batch.zip` из [03_train_batch_colab.ipynb](../notebooks/03_train_batch_colab.ipynb) использует те же пути. Он содержит одного кандидата, выбранного по validation среди завершённых запусков.

Создайте экземпляр `BusiPredictor` один раз при старте backend. Он проверит манифест и SHA-256 файла ONNX, затем загрузит модель в ONNX Runtime на CPU.

```python
from PIL import Image
from serving.inference import BusiPredictor

predictor = BusiPredictor("artifacts/local-inference/serving/config.json")
with Image.open("scan.png") as image:
    result = predictor.predict(image)
```

Маршруты и контракт HTTP описаны в [архитектуре](../docs/architecture.md). Предупреждение об исследовательском назначении и тепловые карты относятся к контракту приложения.
