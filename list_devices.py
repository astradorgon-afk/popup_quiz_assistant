"""List capture device indices that open and can grab a frame.
Run on the Observer PC with the capture card connected and Host outputting HDMI.

    python list_devices.py
"""
import cv2

print("Probing device indices 0-9 ...")
for i in range(10):
    cap = cv2.VideoCapture(i, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # fallback backend
    if cap.isOpened():
        ok, frame = cap.read()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            print(f"  [{i}] OPEN + frame OK  ({w}x{h})  <-- usable")
        else:
            print(f"  [{i}] opens but NO frame (no signal / busy)")
        cap.release()
    else:
        print(f"  [{i}] not present")
print("Done. Put the usable index in .env CAPTURE_DEVICE (or --device N).")
