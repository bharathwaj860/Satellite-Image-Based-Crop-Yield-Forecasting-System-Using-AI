# from roboflow import Roboflow
# import supervision as sv
# import cv2

# rf = Roboflow(api_key="GBXneGBgt2OeLyBC5BSJ")
# project = rf.workspace().project("rice-field-np65y")
# model = project.version(1).model

# result = model.predict("1.jpg", confidence=40).json()

# labels = [item["class"] for item in result["predictions"]]

# detections = sv.Detections.from_roboflow(result)

# label_annotator = sv.LabelAnnotator()
# mask_annotator = sv.MaskAnnotator()

# image = cv2.imread("output.jpg")

# annotated_image = mask_annotator.annotate(
#     scene=image, detections=detections)
# annotated_image = label_annotator.annotate(
#     scene=annotated_image, detections=detections, labels=labels)

# sv.plot_image(image=annotated_image, size=(16, 16))


from roboflow import Roboflow
import supervision as sv
import cv2
import numpy as np
import os

# Step 1: Initialize Roboflow model
rf = Roboflow(api_key="GBXneGBgt2OeLyBC5BSJ")
project = rf.workspace().project("rice-field-np65y")
model = project.version(1).model

# Step 2: Run prediction on input image
input_image_path = "3.jpg"
result = model.predict(input_image_path, confidence=40).json()
predictions = result.get("predictions", [])

# Step 3: Check if predictions exist
if not predictions:
    print("No detections found.")
    exit()

# Step 4: Convert predictions to numpy arrays
xyxy = np.array([
    [
        pred["x"] - pred["width"] / 2,
        pred["y"] - pred["height"] / 2,
        pred["x"] + pred["width"] / 2,
        pred["y"] + pred["height"] / 2
    ]
    for pred in predictions
])

confidence = np.array([pred["confidence"] for pred in predictions])
class_id = np.array([0 for _ in predictions])  # Replace with actual IDs if available
labels = [pred["class"] for pred in predictions]

# Step 5: Create supervision Detections object
detections = sv.Detections(
    xyxy=xyxy,
    confidence=confidence,
    class_id=class_id
)

# Step 6: Read the image
image = cv2.imread(input_image_path)

if image is None:
    raise FileNotFoundError(f"Image '{input_image_path}' not found or unreadable.")

# Step 7: Annotate image
label_annotator = sv.LabelAnnotator()
annotated_image = label_annotator.annotate(scene=image, detections=detections, labels=labels)

# Step 8: Show the result
sv.plot_image(image=annotated_image, size=(16, 16))

# Step 9: Optional - Save the annotated image
output_path = "annotated_output.jpg"
cv2.imwrite(output_path, annotated_image)
print(f"Annotated image saved to {output_path}")
