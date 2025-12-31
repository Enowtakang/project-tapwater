from ultralytics import YOLO
import cv2
from _runtime_var_checks import set_str

model_path = set_str(r"C:\Users\HP\PycharmProjects\cv-uqtr-2026\yolocv\runs\segment\train7\weights\best.pt")
image_path = set_str(r"C:\Users\HP\PycharmProjects\cv-uqtr-2026\data2\images\val\fish_004402427135_09635.png")

image = cv2.imread(image_path)
H, W, _ = image.shape

model = YOLO(model_path)
results = model(image)

for result in results:
    if result.masks is not None:  # check before accessing
        for j, mask in enumerate(result.masks.data):
            mask = mask.numpy() * 255

            # note: cv2.resize expects (width, height)
            mask = cv2.resize(mask, (W, H))

            cv2.imwrite(fr".\mask_{j}.png", mask)
    else:
        print("No masks detected in this image.")
