# معمارية YOLOv12-SOSA-V2

## نظرة عامة

YOLOv12-SOSA-V2 هو نموذج كشف أجسام محسّن يعتمد على بنية YOLOv12 من Ultralytics مع تحسينات معمارية متقدمة مصممة خصيصاً لكشف **سوسة النخيل الحمراء** (Red Palm Weevil). يتضمن ثلاثة تحسينات جوهرية مقارنة بالإصدار V1:

1. **CBAM** بدلاً من ECA — انتباه قناوي + مكاني معاً
2. **SPD-Conv** بدلاً من Conv(s=2) — downsampling بدون فقدان معلومات مكانية
3. **مستوى كشف P2** — مقياس رابع بدقة 160×160 للأجسام الصغيرة جداً

## المكونات الرئيسية

### 1. Backbone (العمود الفقري)

بنية CSP مُحسّنة مع SPD-Conv و CBAM:

```
Input (640×640×3)
    ↓
┌──────────────────────────────────────────────┐
│ Layer 0: Conv(3→64, k=3, s=2)               │  320×320
│          ↓                                   │
│ Layer 1: Conv(64→128, k=3, s=2)             │  160×160
│          ↓                                   │
│ Layer 2: C3k2(128→256, n=2)                  │  160×160
└──────────────────────────────────────────────┘
    ↓ P2 (160×160×256)  ← مستوى كشف جديد!
┌──────────────────────────────────────────────┐
│ Layer 3: SPDConv(256→256) ← بدون فقدان       │  80×80
│          ↓                                   │
│ Layer 4: C3k2(256→512, n=2)                  │  80×80
│          ↓                                   │
│ Layer 5: CBAM(512) ← انتباه قناوي+مكاني     │  80×80
└──────────────────────────────────────────────┘
    ↓ P3 (80×80×512)
┌──────────────────────────────────────────────┐
│ Layer 6: SPDConv(512→512) ← بدون فقدان       │  40×40
│          ↓                                   │
│ Layer 7: A2C2f(512→512, n=4)                 │  40×40
│          ↓                                   │
│ Layer 8: CBAM(512) ← انتباه قناوي+مكاني     │  40×40
└──────────────────────────────────────────────┘
    ↓ P4 (40×40×512)
┌──────────────────────────────────────────────┐
│ Layer 9:  SPDConv(512→1024) ← بدون فقدان      │  20×20
│          ↓                                   │
│ Layer 10: A2C2f(1024→1024, n=1)              │  20×20
│          ↓                                   │
│ Layer 11: CBAM(1024) ← انتباه قناوي+مكاني   │  20×20
└──────────────────────────────────────────────┘
    ↓ P5 (20×20×1024)
```

#### الكتل المستخدمة:

| الكتلة | الوصف | جديد في V2 |
|--------|-------|:----------:|
| Conv | Convolution + BatchNorm + SiLU | |
| C3k2 | CSP block with 2 convolutions | |
| A2C2f | Attention-augmented C2f block (YOLOv12) | |
| **CBAM** | **Convolutional Block Attention Module (قناوي + مكاني)** | ✅ |
| **SPDConv** | **Space-to-Depth + Conv (downsampling بدون فقدان)** | ✅ |

---

### 2. CBAM (Convolutional Block Attention Module)

وحدة انتباه ثنائية المراحل تحل محل ECA في V2. تعمل على القنوات **و**المواقع المكانية معاً:

```
Input (H×W×C)
    │
    ├─── المرحلة 1: Channel Attention (انتباه قناوي) ─────────────────┐
    │                                                                  │
    │   ┌─ AvgPool → (1×1×C) ─┐                                       │
    │   │                      ├──→ Shared MLP → Sigmoid → × Input     │
    │   └─ MaxPool → (1×1×C) ─┘     (Conv1×1→ReLU→Conv1×1)            │
    │                                                                  │
    ├─── المرحلة 2: Spatial Attention (انتباه مكاني) ─────────────────┐
    │                                                                  │
    │   ┌─ AvgPool → (H×W×1) ─┐                                       │
    │   │                      ├──→ Conv7×7 → Sigmoid → × Output       │
    │   └─ MaxPool → (H×W×1) ─┘                                       │
    │                                                                  │
    ↓
Output (H×W×C)
```

**لماذا CBAM أفضل من ECA لسوسة النخيل؟**

| الميزة | ECA (V1) | CBAM (V2) |
|--------|----------|-----------|
| انتباه قناوي | ✅ (avg-pool فقط) | ✅ (avg + max pool + shared MLP) |
| انتباه مكاني | ❌ | ✅ (7×7 conv على avg+max channels) |
| قمع الخلفية المشوشة | محدود | ممتاز (أوراق النخيل، جذع) |
| كشف الآفات الصغيرة | جيد | **ممتاز** |

**المعادلة:**
```
Channel: Mc = σ(MLP(AvgPool(F)) + MLP(MaxPool(F)))
Spatial: Ms = σ(Conv7×7([AvgPool(F'; dim=1); MaxPool(F'; dim=1)]))
Output:  F'' = Ms ⊗ (Mc ⊗ F)
```

---

### 3. SPD-Conv (Space-to-Depth Convolution)

يستبدل Conv(s=2) الذي يفقد 75% من البكسلات عند التصغير. SPD-Conv يحافظ على **كل** المعلومات المكانية:

```
Conv(s=2) التقليدي:                    SPD-Conv (V2):
┌────────────────┐                     ┌────────────────┐
│  4×4 = 16 pixel│                     │  4×4 = 16 pixel│
│       ↓        │                     │       ↓        │
│  stride-2 conv │                     │ Space-to-Depth │ ← إعادة ترتيب فقط
│       ↓        │                     │ (2×2=4 channels│    (لا حذف!)
│  2×2 = 4 pixel │                     │  per pixel)     │
│                │                     │       ↓        │
│  ❌ فُقد 12 pixel│                     │  Conv 1×1      │
│  (75% من التفاصيل)│                   │       ↓        │
└────────────────┘                     │  2×2 = 4 pixel │
                                       │                │
                                       │  ✅ لا فقدان!   │
                                       └────────────────┘
```

**التفاصيل التقنية:**
```
Input:  (B, C, H, W)
    ↓
Space-to-Depth reshape:
    x = x.reshape(B, C, H/2, 2, W/2, 2)
    x = x.permute(0,1,3,5,2,4)          # (B, C, 2, 2, H/2, W/2)
    x = x.reshape(B, 4C, H/2, W/2)      # (B, 4C, H/2, W/2)
    ↓
Conv 1×1: (4C → C_out)
    ↓
Output: (B, C_out, H/2, W/2)
```

**الفوائد لكشف السوسة:**
- يحافظ على التفاصيل الدقيقة للحشرات الصغيرة
- يحسن كشف الأجسام بحجم < 32×32 بكسل
- لا يحتاج stride — كل بكسل يُحفظ ويُعالج

---

### 4. Neck (BiFPN رباعي المستويات)

رقبة BiFPN محسّنة تدعم 4 مستويات (P2, P3, P4, P5) بدلاً من 3:

```
                     P5 (20×20×1024)
                         │
                   ┌─────┴─────┐
                   │ Upsample×2│
                   └─────┬─────┘
                         ↓ (20×20→40×40)
     P4 (40×40) ──→ BiFPNWFF2 ←── P5↑           Layer 13
          │              │
     ┌────┴────┐    A2C2f(512)                   Layer 14
     │         │         │
     │    ┌────┴─────┐   │
     │    │Upsample×2│   │
     │    └────┬─────┘   │
     │         ↓         │
     P3 (80×80) ──→ BiFPNWFF2 ←── P4↑           Layer 16
          │              │
     ┌────┴────┐    A2C2f(256)                   Layer 17
     │         │         │
     │         │    CBAM(256)                     Layer 18
     │         │         │
     │    ┌────┴─────┐   │
     │    │Upsample×2│   │
     │    └────┬─────┘   │
     │         ↓         │
     P2 (160×160) ─→ BiFPNWFF2 ←── N3↑           Layer 20
          │              │
          │         C3k2(128)                     Layer 21
          │              │
          │         CBAM(128)                     Layer 22
          │              │
          │         ★ P2 out (160×160) ────────────────→ Detect
          │              │
          │    ┌────┴─────┐
          │    │ SPDConv  │ (downsample N2)        Layer 23
          │    └────┬─────┘
          │         ↓
          └──→ BiFPNWFF2 ←── N2↓                  Layer 24
                   │
              A2C2f(256)                           Layer 25
                   │
              CBAM(256)                            Layer 26
                   │
                   ★ P3 out (80×80) ──────────────────→ Detect
                   │
          ┌────────┴────────┐
          │    SPDConv      │ (downsample N3)       Layer 27
          └────────┬────────┘
                   ↓
     Layer 14 ──→ BiFPNWFF2 ←── N3↓               Layer 28
                   │
              A2C2f(512)                           Layer 29
                   │
              CBAM(512)                            Layer 30
                   │
                   ★ P4 out (40×40) ──────────────────→ Detect
                   │
          ┌────────┴────────┐
          │    SPDConv      │ (downsample N4)       Layer 31
          └────────┬────────┘
                   ↓
     P5 (Layer 11) ─→ BiFPNWFF2 ←── N4↓           Layer 32
                   │
              C3k2(1024)                           Layer 33
                   │
              CBAM(1024)                           Layer 34
                   │
                   ★ P5 out (20×20) ──────────────────→ Detect
```

#### BiFPNWFF2 (BiFPN Weighted Fusion 2-inputs):

```
Input A (C_a) ─→ Conv1×1 ─┐
                          ├──→ [w_a, w_b] ──→ ReLU ──→ Normalize ──→ Fuse ──→ Conv1×1 ──→ Output
Input B (C_b) ─→ Conv1×1 ─┘
```

**المعادلة:**
```
w = ReLU([w_a, w_b])
w_norm = w / (sum(w) + ε)
Output = Conv1×1(w_norm[0] × Proj(A) + w_norm[1] × Proj(B) + ε)
```

---

### 5. Head (رأس الكشف — 4 مقاييس)

رأس كشف يعمل على 4 مقاييس بدلاً من 3:

```
Detect ← [P2, P3, P4, P5]

┌──────────────────────────────────────────────────────────────────────────┐
│                        4-Level Detection Head                            │
├──────────────┬──────────────┬──────────────┬─────────────────────────────┤
│  P2 (160×160)│  P3 (80×80) │  P4 (40×40) │  P5 (20×20)                 │
│  stride = 4  │  stride = 8  │ stride = 16  │ stride = 32                │
│  25,600 anchor│  6,400 anchor│  1,600 anchor│  400 anchor               │
│              │              │              │                             │
│  للأجسام     │  للأجسام     │  للأجسام     │  للأجسام                    │
│  الصغيرة جداً │  الصغيرة     │  المتوسطة    │  الكبيرة                    │
│  (سوسة <32px)│  (سوسة 32-64)│  (سوسة 64+)  │  (مجموعة سوس)              │
└──────────────┴──────────────┴──────────────┴─────────────────────────────┘
                        │
                  ┌─────┴─────┐
                  │  Detect   │
                  ├───────────┤
                  │ Box (DFL) │ → CIoU + Distribution Focal Loss
                  │ Class (CE)│ → Focal Loss / BCE
                  └───────────┘
```

**مجموع نقاط الكشف:** 25,600 + 6,400 + 1,600 + 400 = **34,000 anchor** (مقابل 8,400 في V1)

### 6. Loss Functions

| الفرع | Loss | الوصف |
|-------|------|-------|
| Classification | Focal Loss / CE | تصنيف الفئات |
| Box Regression | CIoU + DFL | إحداثيات الصندوق + توزيع المواقع |
| Objectness | BCE / Focal | وجود جسم في الخلية |

---

## ملف المعمارية (yolo12_sosa_v2.yaml)

```yaml
nc: 1            # red_palm_weevil
scale: n         # المقياس: n, s, m, l, x
scales:
  n: [0.5, 0.25, 1024]   # [depth, width, max_channels]

backbone:
  # [from, repeats, module, args]
  - [-1, 1, Conv, [64, 3, 2]]           # 0  stem
  - [-1, 1, Conv, [128, 3, 2]]          # 1  stride-4
  - [-1, 2, C3k2, [256, false, 0.25]]   # 2  P2 (160×160) ★
  - [-1, 1, SPDConv, [256]]             # 3  SPD downsample
  - [-1, 2, C3k2, [512, false, 0.25]]   # 4
  - [-1, 1, CBAM, []]                   # 5  P3 (80×80) ★
  - [-1, 1, SPDConv, [512]]             # 6  SPD downsample
  - [-1, 4, A2C2f, [512, true, 4]]      # 7
  - [-1, 1, CBAM, []]                   # 8  P4 (40×40) ★
  - [-1, 1, SPDConv, [1024]]            # 9  SPD downsample
  - [-1, 4, A2C2f, [1024, true, 1]]     # 10
  - [-1, 1, CBAM, []]                   # 11 P5 (20×20) ★

head:
  # ── Top-down (FPN) ──
  - [-1, 1, nn.Upsample, [None, 2, nearest]]       # 12
  - [[-1, 8], 1, BiFPNWFF2, [512]]                 # 13  fuse P5↑ + P4
  - [-1, 2, A2C2f, [512, false, -1]]               # 14
  - [-1, 1, nn.Upsample, [None, 2, nearest]]       # 15
  - [[-1, 5], 1, BiFPNWFF2, [256]]                 # 16  fuse + P3
  - [-1, 2, A2C2f, [256, false, -1]]               # 17
  - [-1, 1, CBAM, []]                              # 18  N3 feature
  - [-1, 1, nn.Upsample, [None, 2, nearest]]       # 19
  - [[-1, 2], 1, BiFPNWFF2, [128]]                 # 20  fuse + P2 ★
  - [-1, 2, C3k2, [128, false]]                    # 21
  - [-1, 1, CBAM, []]                              # 22  → P2 out ★

  # ── Bottom-up (PAN) ──
  - [-1, 1, SPDConv, [128]]                        # 23  SPD downsample ★
  - [[-1, 18], 1, BiFPNWFF2, [256]]                # 24  fuse + N3
  - [-1, 2, A2C2f, [256, false, -1]]               # 25
  - [-1, 1, CBAM, []]                              # 26  → P3 out ★
  - [-1, 1, SPDConv, [256]]                        # 27  SPD downsample ★
  - [[-1, 14], 1, BiFPNWFF2, [512]]                # 28  fuse + N4
  - [-1, 2, A2C2f, [512, false, -1]]               # 29
  - [-1, 1, CBAM, []]                              # 30  → P4 out ★
  - [-1, 1, SPDConv, [512]]                        # 31  SPD downsample ★
  - [[-1, 11], 1, BiFPNWFF2, [1024]]               # 32  fuse + P5
  - [-1, 2, C3k2, [1024, true]]                    # 33
  - [-1, 1, CBAM, []]                              # 34  → P5 out ★

  # ── Detect (4 مقاييس) ──
  - [[22, 26, 30, 34], 1, Detect, [nc]]            # 35  P2+P3+P4+P5 ★
```

> ★ = تحسينات V2 الجديدة

---

## مقارنة V1 vs V2 vs YOLOv12 القياسي

| الميزة | YOLOv12 | YOLOv12-SOSA V1 | YOLOv12-SOSA V2 |
|--------|---------|-----------------|-----------------|
| Attention | ❌ | ECA (قناوي فقط) | **CBAM (قناوي + مكاني)** |
| Downsampling | Conv(s=2) | Conv(s=2) | **SPD-Conv (بدون فقدان)** |
| مستويات الكشف | 3 (P3/P4/P5) | 3 (P3/P4/P5) | **4 (P2/P3/P4/P5)** |
| نقاط الكشف (Anchors) | 8,400 | 8,400 | **34,000** |
| أصغر جسم قابل للكشف | ~32×32 px | ~32×32 px | **~8×8 px** |
| Neck | PANet | BiFPN | BiFPN (4 مستويات) |
| Fusion | Concat | BiFPNWFF2 | BiFPNWFF2 |
| عدد البارامترات (Nano) | ~2.6M | ~2.1M | ~2.5M |
| مناسبة لسوسة النخيل | عادي | جيد | **ممتاز** |

```
┌────────────────────────────────────────────────────────────────────────────┐
│                       V1 vs V2 — ملخص التحسينات                           │
├────────────────────────────────────────────────────────────────────────────┤
│                                                                            │
│  V1:  Input → Conv(s=2)×4 → ECA → BiFPN 3-level → Detect [P3,P4,P5]     │
│         ↓ فقدان 75%   ↓ قناوي     ↓ 8,400 anchor                         │
│                                                                            │
│  V2:  Input → SPDConv×3 → CBAM → BiFPN 4-level → Detect [P2,P3,P4,P5]  │
│         ↓ بدون فقدان  ↓ قناوي+مكاني ↓ 34,000 anchor                       │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## التدريب

```bash
cd scripts

python train.py --model ../models/configs/yolo12_sosa_v2.yaml \
                --data ../data/processed/data.yaml \
                --epochs 100 --imgsz 640 --batch 8 --device auto
```

> **ملاحظة:** مستوى P2 يستخدم ذاكرة GPU أكبر بسبب خرائط الميزات بحجم 160×160. في حال نفاد VRAM، قلّل `--batch` إلى 4.

---

## المراجع

1. **Ultralytics YOLO**: https://github.com/ultralytics/ultralytics
2. **CBAM**: Woo et al., "CBAM: Convolutional Block Attention Module", ECCV 2018
3. **SPD-Conv**: Saha et al., "SPD-Conv: Building Deep Convolutional Neural Networks for Small Object Detection", 2022
4. **BiFPN**: Tan et al., "EfficientDet: Scalable and Efficient Object Detection", CVPR 2020
5. **ECA-Net**: Wang et al., "ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks", CVPR 2020
6. **SAHI**: https://github.com/obss/sahi
7. **CBAM-STN-TPS-YOLO**: Praveen & Jung, "Enhancing Agricultural Object Detection through Spatially Adaptive Attention Mechanisms", 2025
8. **YOLO-LCE**: "A Lightweight YOLOv8 Model for Agricultural Pest Detection", Agronomy, 2025
