from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Create PNG graphs without opening desktop plot windows.
import matplotlib.pyplot as plt
from PIL import Image

# Class folders inside dataset/train and dataset/test (label 0 and label 1).
CLASSES = ("defective", "non_defective")
NAMES = ("Defective", "Non-defective")  # Names shown on graphs and printed output.


class Preprocessing:
    def __init__(self, folder="dataset"):
        self.folder = Path(folder)

    def run(self):
        # Save graphs in the project's media folder for Django to display.
        output_dir = Path("media") / "preprocessing"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Read each real image and its class label from the train/test folders.
        data = {}
        for split in ("train", "test"):
            images, labels = [], []
            for label, cls in enumerate(CLASSES):
                folder = self.folder / split / cls
                if not folder.exists():
                    raise FileNotFoundError(f"Missing folder: {folder}")
                files = sorted(folder.glob("*.png"))
                if not files:
                    raise FileNotFoundError(f"No PNG images found in {folder}")
                for file in files:
                    # Convert to grayscale and resize to 28 x 28 pixels.
                    image = np.array(Image.open(file).convert("L").resize((28, 28)), dtype=np.float32)
                    images.append(image / 255.0)  # Normalize pixel values to 0-1.
                    labels.append(label)          # defective = 0, non_defective = 1.
            data[split] = (np.array(images), np.array(labels))
            print(f"{split.title()}: {len(images)} images, "
                  f"{CLASSES[0]}: {labels.count(0)}, {CLASSES[1]}: {labels.count(1)}")

        # Display the actual 16 training and 4 testing images (4 x 5 grid).
        fig, axes = plt.subplots(4, 5, figsize=(10, 8))
        all_items = [(s, img, lab) for s in ("train", "test")
                     for img, lab in zip(*data[s])]
        for ax, (split, image, lab) in zip(axes.flat, all_items):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{split}: {NAMES[lab]}", fontsize=9)
            ax.axis("off")
        plt.suptitle("Railway Track: Training and Testing Images (28 x 28 grayscale)")
        plt.tight_layout()
        fig.savefig(output_dir / "images.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {output_dir.as_posix()}/images.png")

        # Show class counts and how normalization changes pixel values.
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        x = np.arange(2)
        axes[0].bar(x - .2, [int(sum(data["train"][1] == c)) for c in (0, 1)], .4, label="Train")
        axes[0].bar(x + .2, [int(sum(data["test"][1] == c)) for c in (0, 1)], .4, label="Test")
        axes[0].set_xticks(x, list(NAMES))
        axes[0].set_title("Images per Class")
        axes[0].legend()
        image = data["train"][0][0]
        axes[1].hist((image * 255).ravel(), bins=20, alpha=.5, label="Before (0-255)")
        axes[1].hist(image.ravel(), bins=20, alpha=.5, label="After (0-1)")
        axes[1].set_title("Pixel Normalization")
        axes[1].legend(fontsize=7)
        plt.tight_layout()
        fig.savefig(output_dir / "analysis.png", dpi=150)
        plt.close(fig)
        print(f"Saved: {output_dir.as_posix()}/analysis.png")
        return data


if __name__ == "__main__":
    Preprocessing().run()
