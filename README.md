# YOLOv12-SOSA

مشروع كشف الأجسام (Object Detection) المبني على إطار Ultralytics YOLOv12 مع تحسينات معمارية متخصصة. يُستخدم هذا المشروع بشكل رئيسي في كشف سوسة النخيل الحمراء (Red Palm Weevil) في صور أشجار النخيل.

## المعمارية (Architecture)

### نظرة عامة

YOLOv12-SOSA عبارة عن نموذج كشف أجسام مُحسّن يجمع بين:

1. **Backbone (العمود الفقري):** بنية YOLOv12 الأساسية (Conv, C3k2, A2C2f)
2. **ECA Attention:** وحدة انتباه قنوات فعالة (Efficient Channel Attention) بعد كل مستوى من مستويات P3, P4, P5
3. **BiFPN Neck:** رقبة شبكة الهرم BiFPN مع دمج موزون للميزات متعددة المقاييس
4. **Detect Head:** رأس كشف قياسي من Ultralytics

```
┌─────────────────────────────────────────────────────────────┐
│  Data Augmentation (Mosaic, MixUp, HSV, Augmentation)        │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Backbone (YOLOv12-style CSP/C2f)                          │
│  Stage1: Conv+BN+Act → [+ECA]                              │
│  Stage2: Downsample  → [+ECA]                              │
│  Stage3: Downsample  → [+ECA]                              │
│  Stage4: Downsample  → [+ECA]                              │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Neck: BiFPN (Bidirectional Feature Pyramid Network)         │
│  • Top-Down + Bottom-Up pathways                            │
│  • Learned weights for feature fusion                       │
│  • ECA attention before final output                        │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  Head (Decoupled Detection Head)                            │
│  Branch 1: Classification  (Focal/CE Loss)                  │
│  Branch 2: Box Regression  (CIoU + DFL Loss)               │
│  Branch 3: Objectness      (BCE/Focal Loss)               │
└─────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────┐
│  NMS (Non-Maximum Suppression)                              │
└─────────────────────────────────────────────────────────────┘
```

### المكونات الرئيسية

| المكون | الوصف | التنفيذ |
|--------|-------|---------|
| Data Augmentation | Mosaic, MixUp, HSV | Ultralytics built-in |
| Backbone | YOLOv12 CSP/C2f | Conv + C3k2 + A2C2f blocks |
| ECA | انتباه قنوات فعال | ECA modules بعد P3, P4, P5 |
| Neck | BiFPN مع أوزان متعلمة | BiFPNWFF2 (weighted fusion) |
| Head | رأس كشف منفصل | Detect (cls, box, obj) |
| NMS | قمع القيم غير القصوى | Ultralytics NMS |

## المتطلبات

```bash
pip install -r requirements.txt
pip install -e .
```

## هيكل المشروع

```
yolov12_sosa/
├──  data/                    # البيانات
│   ├──  raw/                 # البيانات الأولية
│   └──  processed/           # البيانات المعالجة
│       └── data.yaml
├──  models/                  # النماذج
│   ├──  configs/             # إعدادات المعمارية
│   │   └── yolo12_sosa.yaml
│   └──  weights/             # الأوزان المدربة
│       ├── best.pt
│       └── last.pt
├──  src/                     # كود المصدر
│   ├──  nn/                  # الوحدات العصبية
│   │   ├── eca.py              # ECA Module
│   │   ├── bifpn.py            # BiFPN Module
│   │   └── register.py         # تسجيل الوحدات
│   └──  utils/               # الأدوات المساعدة
├──  scripts/                 # السكربتات التنفيذية
│   ├── train.py                # التدريب
│   ├── detect.py               # الكشف (مع SAHI)
│   ├── merge_datasets.py       # دمج البيانات
│   └── analyze_datasets.py     # تحليل البيانات
└──  outputs/                 # النتائج
    ├──  detections/
    └──  training/
```

## الاستخدام

### التدريب

```bash
cd scripts
python train.py --data ../data/processed/data.yaml --epochs 100
```

### الكشف

```bash
# كشف عادي
python detect.py --source image.jpg --weights ../models/weights/best.pt

# كشف باستخدام SAHI (للصور الكبيرة)
python detect.py --source image.jpg --weights ../models/weights/best.pt --sahi
```

### تخصيص معاملات SAHI

```bash
python detect.py --source palm_tree.jpg --weights best.pt --sahi \
    --slice-height 640 --slice-width 640 \
    --overlap-height 0.25 --overlap-width 0.25 \
    --conf 0.3
```

## ملف البيانات (data.yaml)

```yaml
path: مسار_جذر_المجموعة
train: images/train
val: images/val
nc: عدد_الفئات
names:
  0: class_a
  1: class_b
```

## دمج مجموعات البيانات

### 1. تحليل مجموعات البيانات

```bash
python analyze_datasets.py dataset1 dataset2
```

### 2. دمج المجموعات

```bash
python merge_datasets.py dataset1 dataset2 --output merged_dataset --class-name red_palm_weevil
```

## مميزات SAHI (Slicing Aided Hyper Inference)

تقنية SAHI مثالية للكشف عن الأجسام الصغيرة في الصور الكبيرة:

- تقسيم الصورة إلى مربعات صغيرة (slices)
- كشف الكائنات في كل مربع
- دمج النتائج مع تجنب القطع
- الحفاظ على الجودة الأصلية

| الخاصية | الكشف العادي | SAHI |
|---------|-------------|------|
| الصور الكبيرة | قد يفوت أجسامًا صغيرة | يكشف جميع الأجسام |
| الجودة | يعتمد على حجم الإدخال | يحافظ على الجودة الأصلية |
| السرعة | أسرع | أبطأ قليلاً |
| الاستخدام الأمثل | صور صغيرة/متوسطة | صور كبيرة جداً |

## الترخيص

يشمل المشروع تكاملًا مع [Ultralytics](https://github.com/ultralytics/ultralytics) وفق ترخيص AGPL-3.0.
