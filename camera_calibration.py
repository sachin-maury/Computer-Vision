import cv2
import numpy as np
import glob
import os

# === CONFIGURATION ===
# Path to folder containing calibration images (change as needed)
calibration_folder = "calibration_images"   # e.g. "leftcamera" or "rightcamera"

# Checkerboard dimensions (number of internal corners)
CHECKERBOARD = (11, 7)

# Termination criteria for corner refinement
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# === PREPARE OBJECT POINTS ===
# Create 3D points in real world space (0,0,0), (1,0,0), (2,0,0), ...
objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= 30  # scale according to real square size (30mm)

# Arrays to store object points and image points
objpoints = []  # 3D points in real world space
imgpoints = []  # 2D points in image plane

# === LOAD CALIBRATION IMAGES ===
# Supports PNG, JPG, JPEG formats
images = []
for ext in ('.png', '.jpg', '*.jpeg'):
    images.extend(glob.glob(os.path.join(calibration_folder, ext)))

print(f"\n🖼️ Found {len(images)} calibration images in '{calibration_folder}' folder.\n")

if len(images) == 0:
    print("⚠️ No images found! Please check the folder path or file extensions.")
    exit()

# === Display image dimensions for verification ===
sample_img = cv2.imread(images[0])
h, w = sample_img.shape[:2]
print(f"📸 Sample image resolution: {w}x{h} pixels\n")

# === FIND CHESSBOARD CORNERS ===
for i, fname in enumerate(images):
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Get image dimensions
    height, width = img.shape[:2]
    print(f"📐 Image {i+1}: {os.path.basename(fname)} → Width: {width}px, Height: {height}px")

    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)

    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)

        cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        cv2.imshow('Detected Corners', img)
        cv2.waitKey(200)

        print(f"✅ Corners detected in image {i+1}/{len(images)}: {os.path.basename(fname)}\n")
    else:
        print(f"❌ Corners NOT found in image {i+1}/{len(images)}: {os.path.basename(fname)}\n")

cv2.destroyAllWindows()

# === CALIBRATE CAMERA ===
if len(objpoints) > 0:
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    print("\n==============================")
    print("🎯 CAMERA CALIBRATION RESULTS")
    print("==============================")
    print(f"Reprojection Error: {ret}")
    print(f"\nCamera Matrix (Intrinsic Parameters):\n{mtx}")
    print(f"\nDistortion Coefficients:\n{dist}")
    print(f"\nRotation Vectors (Extrinsic Parameters):\n{rvecs}")
    print(f"\nTranslation Vectors:\n{tvecs}")

    # === SAVE CALIBRATION RESULTS ===
    np.savez('calibration_data.npz', mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)
    print("\n💾 Calibration data saved as 'calibration_data.npz'")
else:
    print("⚠️ No valid corners detected. Calibration failed.")