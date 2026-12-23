
import cv2
from ultralytics import YOLO

# Load AI model
model = YOLO("yolo11n.pt")

# Open laptop camera
cap = cv2.VideoCapture(0)

print("Starting Human and Object Detection...")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera not detected!")
        break

    # Detect objects
    results = model(frame)

    # Draw boxes and labels
    output = results[0].plot()

    # Show camera window
    cv2.imshow("Human and Object Detection", output)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Close camera
cap.release()
cv2.destroyAllWindows()
