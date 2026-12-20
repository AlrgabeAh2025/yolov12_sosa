#!/usr/bin/env python3
"""
مثال مبسط لاستخدام SAHI للكشف عن السوسة في أشجار النخيل
Simple example for using SAHI to detect weevils in palm tree images
"""

from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from sahi.utils.cv import visualize_object_predictions
import cv2
from pathlib import Path


def detect_with_sahi(
    image_path: str,
    model_path: str = "runs/detect/train/weights/best.pt",
    output_dir: str = "outputs/sahi",
    device: str = "cuda",
    slice_size: int = 640,
    overlap: float = 0.2,
):
    """
    الكشف الذكي باستخدام SAHI للصور الكبيرة
    Smart detection using SAHI for large images
    
    Args:
        image_path: مسار صورة النخلة
        model_path: مسار ملف الوزن المدرب best.pt
        output_dir: مجلد حفظ النتائج
        device: cuda أو cpu
        slice_size: حجم المربع الصغير (640 موصى به)
        overlap: نسبة التداخل (0.2 = 20%)
    """
    
    print("="*60)
    print("🌴 نظام كشف سوسة النخيل بالتكبير الذكي (SAHI)")
    print("="*60)
    
    # إنشاء مجلد النتائج
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 1. تحميل النموذج
    print(f"\n📦 تحميل النموذج من: {model_path}")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=model_path,
        device=device,
        confidence_threshold=0.25,
    )
    print(f"✅ تم تحميل النموذج بنجاح!")
    
    # 2. تشغيل التكبير الذكي (Slicing)
    print(f"\n🔍 معالجة الصورة: {image_path}")
    print(f"   حجم المربع: {slice_size}x{slice_size}")
    print(f"   نسبة التداخل: {overlap:.0%}")
    print(f"   الجهاز: {device}")
    print("   جاري المعالجة...")
    
    result = get_sliced_prediction(
        image=image_path,
        detection_model=detection_model,
        slice_height=slice_size,
        slice_width=slice_size,
        overlap_height_ratio=overlap,
        overlap_width_ratio=overlap,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=1,
    )
    
    # 3. تحميل الصورة الأصلية
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 4. عرض النتائج المرئية
    prediction_visual = visualize_object_predictions(
        image=image,
        object_prediction_list=result.object_prediction_list,
        hide_labels=False,
        hide_conf=False,
        line_thickness=2,
    )
    
    # 5. حفظ النتائج
    base_name = Path(image_path).stem
    
    # حفظ الصورة مع المربعات
    vis_path = output_path / f"{base_name}_detected.jpg"
    vis_bgr = cv2.cvtColor(prediction_visual, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(vis_path), vis_bgr)
    
    # تصدير التنسيقات المختلفة
    result.export_visuals(export_dir=str(output_path), file_name=base_name)
    result.export_coco_annotations(export_path=str(output_path / f"{base_name}_coco.json"))
    
    # 6. طباعة ملخص النتائج
    print("\n" + "="*60)
    print("📊 ملخص النتائج:")
    print("="*60)
    print(f"🔢 عدد الكائنات المكتشفة: {len(result.object_prediction_list)}")
    
    if len(result.object_prediction_list) > 0:
        print("\n📍 تفاصيل الاكتشافات:")
        for i, pred in enumerate(result.object_prediction_list, 1):
            bbox = pred.bbox.to_voc_bbox()  # [xmin, ymin, xmax, ymax]
            score = pred.score.value
            category = pred.category.name if hasattr(pred.category, 'name') else f"class_{pred.category.id}"
            print(f"   {i}. {category}: موقع [{bbox[0]:.0f}, {bbox[1]:.0f}, {bbox[2]:.0f}, {bbox[3]:.0f}] - ثقة {score:.1%}")
    else:
        print("   ⚠️ لم يتم العثور على أي سوسة في الصورة")
    
    print(f"\n💾 تم حفظ النتائج في: {output_path}")
    print("="*60)
    
    return result


if __name__ == "__main__":
    # مثال للاستخدام
    import sys
    
    if len(sys.argv) < 2:
        print("\nالاستخدام:")
        print("  python detect_sahi_example.py <path_to_image.jpg>")
        print("\nمثال:")
        print("  python detect_sahi_example.py palm_tree_001.jpg")
        print("  python detect_sahi_example.py palm_tree_001.jpg --model best.pt --device cuda")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # يمكن تعديل هذه الإعدادات حسب الحاجة
    result = detect_with_sahi(
        image_path=image_path,
        model_path="runs/detect/train/weights/best.pt",  # مسار الوزن المدرب
        output_dir="outputs/sahi_detections",
        device="cuda",  # استخدم "cpu" إذا لم يكن لديك كرت شاشة
        slice_size=640,  # حجم المربع الصغير
        overlap=0.2,  # نسبة التداخل 20%
    )
