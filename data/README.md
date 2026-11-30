# Деректер

Деректердің өзі репозиторийге қосылмаған: Sen1Floods11 суреттерін қайта тарату шарттары толық анықталмаған. Код оларды ресми көзден жүктейді.

- Деректер жинағы: Sen1Floods11 v1.1, қолмен белгіленген бөлігі (HandLabeled), 446 фрагмент
- Ресми көзі: <https://github.com/cloudtostreet/Sen1Floods11>
- Файлдар: `https://storage.googleapis.com/sen1floods11/v1.1/`

## Жүктеу

Толық деректер жинағы (оқыту үшін, шамамен 1–2 ГБ):

```python
from flood.data import prepare, audit
df = prepare('data', include_jrc=False)   # 446 сурет пен маска, ресми бөлу тізімдері
norm, stats = audit(df, 'data/audit')     # геометрияны тексеру және train нормализациясы
```

`prepare` ресми бөлу тізімдерін (`splits/flood_handlabeled/`) және әр фрагменттің `S1Hand` (VV/VH, dB) суреті мен `LabelHand` маскасын жүктейді. Бөлу: train 252, validation 89, test 90, Боливия 15. Тізімдердің көшірмесі: `FloodSegmentation_Defense/data/splits/`.

Тек демонстрацияға арналған екі Боливия суреті:

```bash
cd FloodSegmentation_Defense
python download_demo_data.py
```

## Дайындау

- Белгісі -1 немесе радарлық мәні жоқ пиксельдер шығын мен метрикаға қатыспайды.
- VV/VH мәндері тек train бөлігінің орташа мәні мен стандартты ауытқуы бойынша нормализацияланады.
- 512×512 сурет 256×256 өлшемді төрт бөлікке бөлінеді; оқытуда 90°-қа бұру мен шағылыстыру қолданылады.
