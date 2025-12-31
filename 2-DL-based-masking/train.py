from ultralytics import YOLO


# Path to dataset config file
path_to_config_file = r"C:\Users\HP\PycharmProjects\cv-uqtr-2026\scripts-3\config.yaml"

# Load a pretrained segmentation model (recommended)
model = YOLO("yolov8n-seg.pt")

# Recommended training arguments
train_args = dict(
    data=path_to_config_file,  # config.yaml with nc and names
    epochs=50,                 # train for 1 epoch as test run only, otherwise 50 epochs
    imgsz=640,                 # multiple of 32, standard size
    batch=16,                  # adjust based on CPU/GPU memory
    workers=0,                 # safer on Windows/older CPUs
    deterministic=True         # reproducibility
)

# Start training
model.train(**train_args)


