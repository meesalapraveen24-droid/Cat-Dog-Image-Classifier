from PIL import Image
import os

dataset_path = "dataset/PetImages"

deleted = 0

for category in ["Cat", "Dog"]:
    folder = os.path.join(dataset_path, category)

    print(f"Checking {folder}")

    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)

        try:
            img = Image.open(file_path)
            img.verify()
        except Exception:
            print("Deleting:", file_path)
            os.remove(file_path)
            deleted += 1

print(f"\nDeleted {deleted} corrupted images.")