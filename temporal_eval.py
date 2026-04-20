import cv2
import os
import albumentations as A
from ultralytics import YOLO

print("🤖 Loading YOLOv8-nano...")
model = YOLO("yolov8n.pt")

OUT_DIR = r".\ADAS_Research\Visual_Proofs"
os.makedirs(OUT_DIR, exist_ok=True)

# ⚠️ Change to .mov if your file is a .mov
VIDEO_PATH = "00a1176f-0652080e.mp4" 

# Check if video exists
if not os.path.exists(VIDEO_PATH):
    VIDEO_PATH = "00a1176f-0652080e.mov"

print(f"📸 Opening Video: {VIDEO_PATH}")
cap = cv2.VideoCapture(VIDEO_PATH)

# Quickly jump to and grab exactly Frame 45 and Frame 65
frames = {}
for target_frame in [45, 65]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    ret, frame = cap.read()
    if ret:
        frames[target_frame] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    else:
        print(f"❌ Error reading frame {target_frame}. Is the video long enough?")

cap.release()

CONDITIONS = ['glare', 'fog', 'blur', 'rain']

print("⛈️ Applying mathematical shock and grading...")
for condition in CONDITIONS:
    for frame_idx in [45, 65]:
        img_rgb = frames[frame_idx].copy()
        
        # Apply the weather shock ONLY to Frame 65 (Peak Intensity = 1.0)
        if frame_idx == 65:
            if condition == 'glare':
                aug = A.RandomBrightnessContrast(brightness_limit=(0.5, 1.5), contrast_limit=(-0.2, 0.2), p=1.0)
            elif condition == 'blur':
                aug = A.MotionBlur(blur_limit=(25, 25), p=1.0)
            elif condition == 'rain':
                aug = A.RandomRain(slant_lower=-10, slant_upper=10, drop_length=20, drop_width=2, blur_value=4, brightness_coefficient=0.9, p=1.0)
            elif condition == 'fog':
                aug = A.RandomFog(fog_coef_lower=0.9, fog_coef_upper=0.9, alpha_coef=0.08, p=1.0)
            
            img_rgb = aug(image=img_rgb)['image']

        # Convert back to BGR so OpenCV and YOLO can read it normally
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        
        # conf=0.15 forces the AI to try its hardest to find cars
        results = model(img_bgr, conf=0.15, verbose=False)[0]
        annotated_frame = results.plot() 
        
        # Save the image perfectly named for our LaTeX code
        label = "Clear" if frame_idx == 45 else "Shocked"
        out_name = f"{condition}_{label}_Frame{frame_idx}.jpg"
        save_path = os.path.join(OUT_DIR, out_name)
        
        cv2.imwrite(save_path, annotated_frame)
        print(f"✅ Saved: {out_name} | Cars found: {len(results.boxes)}")

print(f"\n🚀 ALL 8 VISUAL PROOFS SAVED TO: {OUT_DIR}")