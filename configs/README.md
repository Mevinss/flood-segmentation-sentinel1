# Тәжірибе конфигурациялары

Әр файл `flood.train.train()` функциясына берілетін параметрлер. Барлық модель үшін ортақ мәндер `flood/train.py` ішіндегі `DEFAULT` сөздігінде.

| Файл | Тәжірибе | Модель |
|---|---|---|
| `E02_unet.json` | E02 | Қарапайым U-Net, нөлден |
| `E03_resnet34_scratch.json` | E03 | ResNet-34 U-Net, нөлден |
| `E04_resnet34_imagenet.json` | E04 | ResNet-34 U-Net, ImageNet салмақтарымен |
| `E05_attention_resnet34.json` | E05 | Attention U-Net, ResNet-34 (сақталған `config.json`-пен бірдей) |

E01 (Otsu) оқытылмайды, сондықтан конфигурациясы жоқ: шек әр суреттің VH арнасы бойынша есептеледі (`flood/evaluate.py`, `otsu`).

Қолдану мысалы (Colab, GPU):

```python
import json
from flood.train import train
config = json.load(open('configs/E05_attention_resnet34.json'))
train(df, norm, 'runs/attention_resnet34_seed42', config)
```
