"""camera_test.py — Quick Camera Check"""
import cv2
import sys

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Cannot open camera (index 0). Try index 1 or 2.")
    sys.exit(1)

print("[INFO] Camera opened. Press ESC to close.")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imshow("Camera Test — ESC to quit", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()
