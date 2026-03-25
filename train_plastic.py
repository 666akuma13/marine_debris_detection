from ultralytics import YOLO

print("="*50)
print("PLASTIC WASTE — CLEAN TRAINING")
print("Target: 80-85% mAP")
print("50 Epochs — Pure Plastic Dataset")
print("="*50)

model = YOLO("yolov8s.pt")

results = model.train(
    data="plastic_data.yaml",
    epochs=50,
    imgsz=416,
    batch=8,
    patience=20,
    save=True,
    save_period=5,
    device="0",
    project="marine_training",
    name="plastic_clean",
    pretrained=True,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    warmup_momentum=0.8,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    flipud=0.3,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.0,
    verbose=True,
    workers=0,
)

print("\n" + "="*50)
print("TRAINING COMPLETE!")
print("="*50)
print(f"mAP50:     {results.results_dict['metrics/mAP50(B)']*100:.1f}%")
print(f"mAP50-95:  {results.results_dict['metrics/mAP50-95(B)']*100:.1f}%")
print(f"Precision: {results.results_dict['metrics/precision(B)']*100:.1f}%")
print(f"Recall:    {results.results_dict['metrics/recall(B)']*100:.1f}%")
print(f"\nBest model: marine_training/plastic_clean/weights/best.pt")