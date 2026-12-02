# Тесттер

Соңғы іске қосу: **17 / 17 тест өтті**, 0 сәтсіз, жалпы уақыт ≈ 37 с.

Нәтиже `pytest` арқылы CPU-да алынды (Python 3.13, torch 2.15.0 — репозиторийдегі `requirements.txt` torch 2.6.0 көрсетеді; осы нұсқамен бөлек іске қосылған жоқ).

```bash
python -m pip install -r requirements-colab.txt torch pytest
python -m pytest tests -q --junitxml=junit.xml
```

(Қарапайым `python -m unittest discover -s tests -v` командасы да жұмыс істейді.)

## Топтар бойынша

| Топ | Тест саны | Өтті | Уақыт, с |
|---|---|---|---|
| `tests.test_core.CoreTests` | 5 | 5 | 0.0 |
| `tests.test_improve.ImproveTests` | 6 | 6 | 35.7 |
| `tests.test_pipeline.PipelineTests` | 6 | 6 | 1.1 |

## Тесттер тізімі

**`tests.test_core.CoreTests`**

- ✅ `test_assemble`
- ✅ `test_empty_target_penalized`
- ✅ `test_loss_ignores_invalid`
- ✅ `test_metrics_and_invalid`
- ✅ `test_split_leakage`

**`tests.test_improve.ImproveTests`**

- ✅ `test_boundary_map_marks_edges_only`
- ✅ `test_end_to_end_train_resume_evaluate`
- ✅ `test_loss_ignores_nan_outside_valid_and_backprops`
- ✅ `test_lovasz_ignores_invalid_and_rewards_correct`
- ✅ `test_patch_restores_loss`
- ✅ `test_tta_equivariance_and_full_mode`

**`tests.test_pipeline.PipelineTests`**

- ✅ `test_annotation_nodata_does_not_change_input`
- ✅ `test_export_and_jrc_alignment`
- ✅ `test_joint_augmentation_alignment`
- ✅ `test_models_forward_backward`
- ✅ `test_normalization_train_only_and_invalid_patch`
- ✅ `test_resume_continues_epoch`

## Не тексеріледі

- `test_core`: метрикалар (IoU, F1) және белгісіз пикселдер, белгісіз пикселдерді шығыннан алып тастау, бос мақсатты жазалау, 256×256 бөліктерді 512×512 суретке жинау, бөлу тізімдерінде деректің «ағып кетпеуі» (split leakage).
- `test_pipeline`: нормализация тек train бөлігінен есептелетіні, сурет пен маска аугментациясының сәйкестігі, белгідегі «дерек жоқ» пикселдің кіріске әсер етпеуі, GeoTIFF экспорты мен JRC туралауы, модельдердің forward/backward өтуі, оқытудың үзілген дәуірден жалғасуы.
- `test_improve`: шекара картасы, Lovász шығыны, шығынның NaN-ға төзімділігі, шығынды патчтау және қайтару, TTA эквиваринттілігі, бастан-аяқ оқыту, жалғастыру және бағалау.

Тесттер синтетикалық шағын массивтермен жұмыс істейді, Sen1Floods11 суреттерін жүктемейді. Олар кодтың дұрыстығын тексереді, ал модельдің сапасы — [README-дегі кестеде](../README.md#нәтижелер) (Colab-тағы нақты есептеулер).
