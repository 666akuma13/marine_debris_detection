from roboflow import Roboflow

rf = Roboflow(api_key="N6hNizS4B7PIz5jEIwCi")

print("Downloading plastic waste dataset...")
try:
    project = rf.workspace("masterthesis-4uovn").project("plastic-waste-qczkq")
    version = project.version(2)
    dataset = version.download("yolov8")
    print(f"✅ Downloaded to: {dataset.location}")
except Exception as e:
    print(f"❌ Failed: {e}")