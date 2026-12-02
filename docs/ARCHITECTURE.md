# Архитектура

Бұл құжат жобаның қалай құрылғанын түсіндіреді: деректер қайдан келеді, модель қалай жасалған, нәтиже қалай бағаланады және қандай шектеулер бар.

![Құбыр схемасы](assets/architecture.svg)

## 1. Контекст

```mermaid
flowchart LR
    S[Sen1Floods11<br/>ресми дерек көзі] -->|flood.data.prepare| D[(Жергілікті data/<br/>GitHub-қа қосылмайды)]
    D --> T[flood.train<br/>Google Colab, T4 GPU]
    T -->|best.pt| E[export_checkpoint.py]
    E -->|joblib, 91 МБ| M[(models/attention_unet_resnet34.joblib)]
    M --> I[inference.py<br/>CPU]
    I --> P[prediction.tif<br/>0 құрлық, 1 су, 255 дерек жоқ]
    T --> R[reports/<br/>кестелер, журналдар]
```

## 2. Қабаттар

| Қабат | Файл | Міндеті |
|---|---|---|
| Деректер | `flood/data.py` | Ресми бөлу тізімдерін және суреттерді жүктеу, геометрияны тексеру, train статистикасымен нормализация, `FloodDataset` |
| Модельдер | `flood/models.py` | `PlainUNet`, ResNet-34 U-Net (`segmentation_models_pytorch`), Attention U-Net (`GatedSkip`) |
| Оқыту | `flood/train.py` | Оқыту циклі, checkpoint сақтау, үзілген жерден жалғастыру, overfit-тексеру |
| Бағалау | `flood/evaluate.py` | Otsu базасы, шекті validation бойынша таңдау, IoU/F1, карталар, растр экспорты |
| Ортақ функциялар | `flood/core.py` | Метрикалар, маскаланған шығын, бөліктерді жинау, бөлу тізімдерін тексеру |
| Қосымша жақсартулар | `flood/improve.py` | Шекара шығыны, TTA, көп seed-ті бағалау (негізгі нәтижелерге кірмейді) |
| Дайын модельді қолдану | `FloodSegmentation_Defense/inference.py` | Joblib жүктеу және GeoTIFF болжамы, GPU қажет емес |

## 3. Модель

Үздік модель — **Attention U-Net**: `segmentation_models_pytorch` кітапханасындағы U-Net, энкодері ImageNet-те алдын ала оқытылған ResNet-34, кіріс 2 арна (VV, VH), шығыс 1 арна (су логиті).

Қарапайым U-Net-тен айырмасы: декодердің әр сатысындағы skip-байланыс `GatedSkip` блогынан өтеді. Блок декодер белгілерінен кеңістіктік «назар картасын» (0–1) есептейді де, skip-белгілерді соған көбейтеді. Сонымен модель сәйкес емес skip-ақпаратты әлсіретеді.

| Параметр | Мәні |
|---|---|
| Кіріс | 2 × 256 × 256 (512×512 сурет төрт бөлікке бөлінеді) |
| Шығын | BCE + Dice, белгісіз пикселдер маскаланады |
| Оңтайландырғыш | AdamW, lr 1e-4, пакет 8 |
| Тоқтату | ≤ 100 дәуір, валидациялық IoU 15 дәуір өспесе тоқтайды |
| Seed | 42 (барлық модель үшін бір ғана seed) |
| Үздік дәуір | 34 (барлығы 49 дәуір орындалды) |
| Шек | 0,473 (тек валидация бойынша таңдалған) |

## 4. Деректер моделі

```mermaid
erDiagram
    CHIP ||--|| S1HAND : "VV/VH суреті"
    CHIP ||--|| LABELHAND : "қолмен белгіленген маска"
    CHIP }o--|| SPLIT : "ресми бөлу"
    SPLIT { string name "train 252, valid 89, test 90, bolivia 15" }
    CHIP { string id "мысалы Bolivia_103757" string country }
    S1HAND { float vv_db float vh_db }
    LABELHAND { int value "-1 белгісіз, 0 құрлық, 1 су" }
```

Бөлу тізімдері `FloodSegmentation_Defense/data/splits/` ішінде сақталған. Боливия бөлігі тек соңғы тексеруге арналған, оқытуға және шекті таңдауға қатыспайды.

## 5. Негізгі ағындар

### 5.1 Оқыту және таңдау

```mermaid
sequenceDiagram
    participant C as Colab ноутбугі
    participant D as flood.data
    participant T as flood.train
    participant E as flood.evaluate
    C->>D: prepare(), audit()
    D-->>C: 446 сурет, train статистикасы
    C->>T: train(df, norm, out, config)
    loop әр дәуір
        T->>T: train бөлігінде оқыту, valid IoU есептеу
        T->>T: үздік checkpoint сақтау
    end
    C->>E: evaluate(df, out, best.pt)
    E->>E: шекті valid бойынша таңдау
    E-->>C: test және Боливия метрикалары
```

### 5.2 Дайын модельмен болжам

```mermaid
sequenceDiagram
    participant U as Пайдаланушы
    participant I as inference.py
    participant M as joblib моделі
    U->>I: --model, --image, --output
    I->>M: load_export()
    I->>I: нормализация, 4 бөлікке бөлу
    I->>M: forward (CPU)
    I->>I: бөліктерді жинау, шекпен 0/1, дерексіз = 255
    I-->>U: prediction.tif (координаттары бастапқыдай)
```

## 6. Қауіпсіздік және қайталанымдылық

- **Joblib — pickle форматы.** Файлды тек сенімді көзден жүктеңіз. Бұл репозиторийдегі файлдың салмақтары мен болжамдарының бастапқы `best.pt`-ке сәйкестігі `FloodSegmentation_Defense/outputs/checkpoint_export_verification.json` ішінде тексерілген.
- **Құпия деректер жоқ.** Репозиторийде тек ашық Sen1Floods11 суреттерінен алынған нәтижелер бар; `.env`, кілттер және жеке деректер `.gitignore` арқылы шығарылған. Толығырақ: [DATA.md](DATA.md).
- **Қайталанымдылық.** Бөлу тізімдері бекітілген, seed 42, нормализация тек train бөлігінен есептеледі, конфигурациялар `configs/` ішінде.

## 7. Орналастыру

Серверлік бөлік жоқ. Оқыту — Google Colab (Tesla T4, бір модельге шамамен 25–35 минут). Қолдану — жергілікті `inference.py` немесе `FloodSegmentation_KZ.ipynb` ноутбугі.

## 8. Шектеулер мен ымыралар

- Барлық модель бір seed-пен оқытылды. Attention U-Net пен ResNet-34 U-Net арасындағы 0,40 пайыздық тармақ айырма кездейсоқ болуы мүмкін, сондықтан назар блоктарының артықшылығы дәлелденген жоқ.
- `FloodSegmentation_Defense/outputs/demo_metrics.json` тек екі Боливия суретін қамтиды. Онда Otsu сәл жоғары IoU береді, бірақ екі сурет статистика үшін өте аз; негізгі салыстыру — 90 тест суреті мен 15 Боливия суреті.
- Деректегі су маскасына тұрақты су (өзен, көл) да кіреді; «жаңадан су басқан жерді» бөліп алу үшін тасқынға дейінгі сурет қажет.
- Деректерде Орталық Азия жоқ: Қазақстанда қолданар алдында жергілікті деректе тексеру керек.
- `FloodSegmentation_Improve.ipynb` (шекара шығыны, TTA, көп seed) әлі іске қосылмаған, нәтижесі кестеге кірмейді.
- Mermaid диаграммалары GitHub-та көрсетіледі, бірақ жергілікті түрде көрсетілімі тексерілген жоқ.
