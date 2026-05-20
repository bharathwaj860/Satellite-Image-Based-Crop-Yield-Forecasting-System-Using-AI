# from roboflow import Roboflow
# import supervision as sv
# import cv2
# import numpy as np

# # Initialize Roboflow
# rf = Roboflow(api_key="cto2SFwA0t7Z5g5qqOQi")
# project = rf.workspace().project("satellite-crops-vv6cg-n8ilt")
# model = project.version(1).model

# # Predict
# result = model.predict("2.jpg", confidence=40).json()
# predictions = result["predictions"]
# print(f"Predictions: {predictions}")
# # If no predictions, stop early
# if not predictions:
#     print("No predictions found.")
#     exit()

# # Extract detection data
# xyxy = np.array([
#     [
#         pred["x"] - pred["width"] / 2,
#         pred["y"] - pred["height"] / 2,
#         pred["x"] + pred["width"] / 2,
#         pred["y"] + pred["height"] / 2
#     ] for pred in predictions
# ])

# confidences = np.array([pred["confidence"] for pred in predictions])
# class_ids = np.array([0 for _ in predictions])  # Replace with real class IDs if needed
# labels = [pred["class"] for pred in predictions]

# # Create Detections object
# detections = sv.Detections(
#     xyxy=xyxy,
#     confidence=confidences,
#     class_id=class_ids
# )

# # Load the original image
# image = cv2.imread("1.jpg")
# if image is None:
#     raise FileNotFoundError("Image file '1.jpg' not found.")

# # Annotate image
# label_annotator = sv.LabelAnnotator()
# annotated_image = label_annotator.annotate(scene=image, detections=detections, labels=labels)

# # Display and save
# sv.plot_image(image=annotated_image, size=(16, 16))
# cv2.imwrite("annotated_result.jpg", annotated_image)
# print("Annotated image saved as 'annotated_result.jpg'")


from roboflow import Roboflow
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Initialize Roboflow
rf = Roboflow(api_key="cto2SFwA0t7Z5g5qqOQi")
project = rf.workspace().project("satellite-crops-vv6cg-n8ilt")
model = project.version(1).model

# Predict
result = model.predict("4.jpg", confidence=40).json()
predictions = result["predictions"]
print(f"Predictions: {predictions}")
if not predictions:
    print("No predictions found.")
    exit()

# Load image
image = cv2.imread("4.jpg")
if image is None:
    raise FileNotFoundError("Image file '2.jpg' not found.")

# Draw masks and labels
for pred in predictions:
    points = pred["points"]
    label = f"{pred['class']} {int(pred['confidence'] * 100)}%"

    # Convert points to integer numpy array
    polygon = np.array([[int(p["x"]), int(p["y"])] for p in points], np.int32)
    polygon = polygon.reshape((-1, 1, 2))

    # Draw filled polygon (semi-transparent)
    overlay = image.copy()
    cv2.fillPoly(overlay, [polygon], color=(0, 255, 255))
    image = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)

    # Compute text position (center of polygon)
    M = cv2.moments(polygon)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        cv2.putText(image, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

# Save and display result
cv2.imwrite("masked_output.jpg", image)
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

print("Masked image saved as 'masked_output.jpg'")
