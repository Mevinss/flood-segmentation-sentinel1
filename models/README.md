# Оқытылған модельдер

| Модель | Файл | Қайда |
|---|---|---|
| Attention U-Net, ResNet-34 (E05), 34-дәуір, шек 0,473 | `attention_unet_resnet34.joblib` (91 МБ) | [`FloodSegmentation_Defense/models/`](../FloodSegmentation_Defense/models/) |
| Сол модельдің бастапқы PyTorch checkpoint файлы | `best.pt` (295 МБ) | Автордың Google Drive бумасы (GitHub-тың 100 МБ шегінен үлкен) |

Joblib файлы `best.pt` файлынан `FloodSegmentation_Defense/export_checkpoint.py` арқылы жасалған. Салмақтар мен болжамдардың дәл сәйкес келетіні `FloodSegmentation_Defense/outputs/checkpoint_export_verification.json` ішінде тексерілген.

Қолдану:

```bash
cd FloodSegmentation_Defense
python inference.py --model models/attention_unet_resnet34.joblib --image data/S1Hand/Bolivia_103757_S1Hand.tif --output outputs/prediction.tif
```

Joblib файлын тек сенімді көзден жүктеңіз: ол pickle форматына негізделген.
