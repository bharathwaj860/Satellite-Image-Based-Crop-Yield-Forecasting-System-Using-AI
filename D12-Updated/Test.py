from roboflow import Roboflow
import supervision as sv
import cv2

rf = Roboflow(api_key="cto2SFwA0t7Z5g5qqOQi")
project = rf.workspace().project("satellite-crops-vv6cg-n8ilt")
model = project.version(1).model

result = model.predict("1.jpg", confidence=40, overlap=30).json()

labels = [item["class"] for item in result["predictions"]]

detections = sv.Detections.from_roboflow(result)

label_annotator = sv.LabelAnnotator()
mask_annotator = sv.MaskAnnotator()

image = cv2.imread("your_image.jpg")

annotated_image = mask_annotator.annotate(
    scene=image, detections=detections)
annotated_image = label_annotator.annotate(
    scene=annotated_image, detections=detections, labels=labels)

sv.plot_image(image=annotated_image, size=(16, 16))