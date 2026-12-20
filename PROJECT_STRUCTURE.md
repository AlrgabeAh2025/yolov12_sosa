# هيكل مشروع YOLOv12-SOSA

## التنظيم العام

```
yolov12_sosa/
├──  data/                    # جميع البيانات
│   ├──  raw/                 # البيانات الأولية (مجموعات المصدر)
│   │   ├── red-palm-weevil-1/
│   │   └── Red-weevil-classification--1/
│   └──  processed/           # البيانات المعالجة
│       └── data.yaml           # ملف الدمج النهائي
│
├──  models/                  # النماذج والأوزان
│   ├──  configs/             # إعدادات المعمارية
│   │   └── yolo12_sosa.yaml    # ملف معمارية SOSA
│   └──  weights/             # الأوزان المدربة
│       ├── best.pt             # أفضل نموذج
│       └── last.pt             # آخر نموذج
│
├──  src/                     # كود المصدر
│   ├──  nn/                  # الوحدات العصبية
│   │   ├── __init__.py
│   │   ├── eca.py              # Efficient Channel Attention
│   │   ├── bifpn.py            # BiFPN Weighted Fusion
│   │   └── register.py         # تسجيل الوحدات
│   └──  utils/               # الأدوات المساعدة
│       ├── __init__.py
│       └── parse_model_ext.py  # امتدادات Ultralytics
│
├──  scripts/                 # السكربتات التنفيذية
│   ├── train.py                # التدريب
│   ├── detect.py               # الكشف (مع SAHI)
│   ├── detect_sahi_example.py  # مثال SAHI
│   ├── merge_datasets.py       # دمج البيانات
│   └── analyze_datasets.py     # تحليل البيانات
│
├──  outputs/                 # النتائج
│   ├──  detections/          # نتائج الكشف
│   └──  training/            # نتائج التدريب
│
├──  docs/                    # التوثيق
│
├──  README.md                # الدليل الرئيسي
├──  PROJECT_STRUCTURE.md     # هذا الملف
├──  requirements.txt         # المتطلبات
└──  pyproject.toml           # إعدادات التثبيت
```

## الوحدات العصبية (Neural Network Modules)

### ECA (Efficient Channel Attention)

**الملف:** `src/nn/eca.py`

وحدة انتباه خفيفة الوزن تعمل على تحسين تمثيل القنوات دون زيادة كبيرة في التعقيد الحسابي. تستخدم:
- Adaptive Average Pooling لتقليل البعد المكاني
- Convolution 1D لتعلم العلاقات بين القنوات
- Sigmoid activation للحصول على weights

### BiFPNWFF2 (BiFPN Weighted Fusion)

**الملف:** `src/nn/bifpn.py`

وحدة دمج ميزات ثنائية الاتجاه مع أوزان متعلمة:
- Projection layers لتوحيد الأبعاد
- Learnable weights للدمج المرن
- Normalization للاستقرار

## الاستخدام

### التدريب

```bash
cd scripts
python train.py --data ../data/processed/data.yaml --epochs 100
```

### الكشف

```bash
cd scripts
python detect.py --weights ../models/weights/best.pt --source image.jpg --sahi
```

### دمج البيانات

```bash
cd scripts
python merge_datasets.py ../data/raw/dataset1 ../data/raw/dataset2 --output ../data/processed/
```
