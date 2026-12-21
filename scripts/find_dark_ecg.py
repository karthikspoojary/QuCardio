import cv2, numpy as np, os, glob, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
base = ROOT + "/data/ECG Dataset for Heart Condition Classification/ECG Dataset/ECG Dataset"
imgs = glob.glob(base + "/**/*.png", recursive=True)
imgs = [p for p in imgs if not p.endswith("Zone.Identifier")]

dark_bg = []
for p in imgs[:80]:
    img = cv2.imread(p)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    m = float(np.median(gray))
    if m < 128:
        dark_bg.append((p, m))

print("Dark-background ECGs found:", len(dark_bg))
for p, m in dark_bg[:3]:
    print(" ", os.path.basename(p), "median=", round(m, 1))

if not dark_bg:
    print("(none in first 80 — dataset is all light-background)")
