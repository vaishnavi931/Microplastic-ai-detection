import os
import random
import shutil
from ultralytics import YOLO

# ==============================
# STEP 0: DATA CLEANING
# ==============================

from PIL import Image

def clean_dataset(img_dir, lbl_dir):
    images = os.listdir(img_dir)
    removed = 0

    for file in images:
        img_path = os.path.join(img_dir, file)
        lbl_path = os.path.join(lbl_dir, file.replace(".jpg", ".txt"))

        # ❌ Remove if label missing
        if not os.path.exists(lbl_path):
            os.remove(img_path)
            removed += 1
            continue

        # ❌ Remove empty label file
        if os.path.getsize(lbl_path) == 0:
            os.remove(img_path)
            os.remove(lbl_path)
            removed += 1
            continue

        # ❌ Remove corrupted images
        try:
            img = Image.open(img_path)
            img.verify()
        except:
            os.remove(img_path)
            if os.path.exists(lbl_path):
                os.remove(lbl_path)
            removed += 1

    print(f"🧹 Removed {removed} bad samples")

# Run cleaning on training dataset


# Count class distribution
from collections import Counter

def check_class_balance(lbl_dir):
    counter = Counter()

    for file in os.listdir(lbl_dir):
        with open(os.path.join(lbl_dir, file), "r") as f:
            for line in f:
                cls = int(line.split()[0])
                counter[cls] += 1

    print("📊 Class distribution:", counter)




def validate_labels(lbl_dir):
    for file in os.listdir(lbl_dir):
        path = os.path.join(lbl_dir, file)
        with open(path, "r") as f:
            lines = f.readlines()

        valid_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) == 5:
                valid_lines.append(line)

        with open(path, "w") as f:
            f.writelines(valid_lines)

    print("✅ Labels validated")



# ==============================
# STEP 1: TAKE HALF DATA + SPLIT (70/15/15)
# ==============================

base = "final_dataset"

train_img = os.path.join(base, "train/images")
train_lbl = os.path.join(base, "train/labels")

val_img = os.path.join(base, "val/images")
val_lbl = os.path.join(base, "val/labels")

test_img = os.path.join(base, "test/images")
test_lbl = os.path.join(base, "test/labels")

clean_dataset(train_img, train_lbl)
validate_labels(train_lbl)
check_class_balance(train_lbl)

os.makedirs(val_img, exist_ok=True)
os.makedirs(val_lbl, exist_ok=True)
os.makedirs(test_img, exist_ok=True)
os.makedirs(test_lbl, exist_ok=True)

images = os.listdir(train_img)
random.shuffle(images)

# 👉 TAKE ONLY 50% DATA
half_n = len(images) // 2
images = images[:half_n]

print(f"⚡ Using only {half_n} images out of {len(os.listdir(train_img))}")

# SPLIT
n = len(images)
test_split = int(0.15 * n)
val_split = int(0.15 * n)

test_files = images[:test_split]
val_files = images[test_split:test_split + val_split]

# Move to test
for file in test_files:
    shutil.move(os.path.join(train_img, file), os.path.join(test_img, file))
    shutil.move(
        os.path.join(train_lbl, file.replace(".jpg", ".txt")),
        os.path.join(test_lbl, file.replace(".jpg", ".txt"))
    )

# Move to val
for file in val_files:
    shutil.move(os.path.join(train_img, file), os.path.join(val_img, file))
    shutil.move(
        os.path.join(train_lbl, file.replace(".jpg", ".txt")),
        os.path.join(val_lbl, file.replace(".jpg", ".txt"))
    )

print("✅ Half dataset split completed")

# ==============================
# STEP 2: CREATE data.yaml
# ==============================

yaml_content = f"""
train: {base}/train/images
val: {base}/val/images
test: {base}/test/images

nc: 4
names: ['fiber', 'fragment', 'film', 'pellet']
"""

with open("data.yaml", "w") as f:
    f.write(yaml_content)

print("✅ data.yaml created")

# ==============================
# STEP 3: TRAIN YOLOv8
# ==============================

model = YOLO("yolov8s.pt")

model.train(
    data="data.yaml",
    epochs=5,
    imgsz=640
)

print("✅ Training complete!")
print("📁 Model saved at: runs/detect/train/weights/best.pt")