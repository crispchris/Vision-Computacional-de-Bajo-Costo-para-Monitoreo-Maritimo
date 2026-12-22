"""
Tkinter viewer that draws the YOLO boxes of a dataset folder (images/ +
labels/) over each image, to check labels by eye.

Usage examples
--------------
# Browse correct-labels/train (the default folder)
python Auxiliar/Datasets/bbox_viewer.py

# Browse the test split
python Auxiliar/Datasets/bbox_viewer.py --path Dataset/labeled/correct-labels/test

# Browse one raw source folder before conversion
python Auxiliar/Datasets/bbox_viewer.py --path "Dataset/labeled/uncorrect-labels/train/video 3"

Notes
-----
Navigate with the Prev/Next buttons, the Left/Right arrow keys or a/d. Another
folder can be loaded from the window (type it and press Enter/Load, or
Browse...). Only label lines with exactly 5 values (class xc yc w h) are drawn;
an image without boxes is shown as 'background'.
"""

import argparse
import tkinter as tk
from tkinter import ttk, filedialog
from pathlib import Path
from PIL import Image, ImageTk

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Trainings"))
from project_paths import LABELED_DIR as DATA_DIR  # noqa: E402


class BBoxViewer:
    """Window that shows one image at a time with its label boxes."""

    def __init__(self, root, initial_path: Path):
        """Build the window on `root` and load the folder `initial_path`."""
        self.root = root
        self.root.title("Bounding Box Viewer")

        self.dataset_path = initial_path
        self.images = []
        self.current_index = 0
        self.image_ref = None

        self.canvas_width = 1200
        self.canvas_height = 800

        self._build_ui()
        self._bind_keys()
        self._load_dataset()

    def _build_ui(self):
        """Create the folder bar, the canvas and the navigation buttons."""
        top =ttk.Frame(self.root)
        top.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(top, text="Folder:").pack(side=tk.LEFT)

        self.path_var = tk.StringVar(value=str(self.dataset_path))
        self.path_entry = ttk.Entry(top, textvariable=self.path_var, width=60)
        self.path_entry.pack(side=tk.LEFT, padx=5)
        self.path_entry.bind("<Return>", self._on_path_enter)

        ttk.Button(top, text="Browse...", command=self._browse_folder).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Load", command=self._on_path_enter).pack(side=tk.LEFT, padx=2)

        self.status_label = ttk.Label(top, text="No images loaded")
        self.status_label.pack(side=tk.RIGHT, padx=10)

        self.canvas = tk.Canvas(
            self.root, width=self.canvas_width,
            height=self.canvas_height, bg="#333"
        )
        self.canvas.pack(padx=5, pady=5)

        bottom = ttk.Frame(self.root)
        bottom.pack(fill=tk.X, padx=5, pady=5)

        self.prev_btn = ttk.Button(bottom, text="←  Prev", command=self._prev_image)
        self.prev_btn.pack(side=tk.LEFT, padx=5)

        self.next_btn = ttk.Button(bottom, text="Next  →", command=self._next_image)
        self.next_btn.pack(side=tk.LEFT, padx=5)

        self.counter_label = ttk.Label(bottom, text="")
        self.counter_label.pack(side=tk.LEFT, padx=15)

        ttk.Button(bottom, text="Close", command=self.root.destroy).pack(side=tk.RIGHT, padx=5)

    def _browse_folder(self):
        """Pick a folder with a dialog and load it."""
        folder =filedialog.askdirectory(
            initialdir=str(self.dataset_path.parent),
            title="Select dataset folder (must contain images/ and labels/)"
        )
        if folder:
            self.path_var.set(folder)
            self._on_path_enter()

    def _on_path_enter(self, event=None):
        """Load the folder typed in the path entry."""
        new_path = Path(self.path_var.get()).resolve()
        self.dataset_path = new_path
        self._load_dataset()

    def _load_dataset(self):
        """List the images of <folder>/images and show the first one."""
        img_dir = self.dataset_path / 'images'

        if not img_dir.is_dir():
            self.status_label.config(text=f"Not found: {img_dir}")
            self.images = []
            self.canvas.delete("all")
            return

        self.images = sorted([
            p for p in img_dir.iterdir()
            if p.suffix.lower() in ('.png', '.jpg', '.jpeg')
        ])
        self.current_index = 0
        self._update_buttons()

        folder_name = self.dataset_path.name
        if self.images:
            self.status_label.config(text=f"{folder_name} — {len(self.images)} images")
            self._show_image()
        else:
            self.status_label.config(text=f"{folder_name} — No images found")
            self.canvas.delete("all")

    def _show_image(self):
        """Draw the current image, scaled to the canvas, with its boxes."""
        if not self.images:
            return

        img_path = self.images[self.current_index]
        lbl_path = self.dataset_path / 'labels' / (img_path.stem + '.txt')

        pil_img = Image.open(img_path)
        img_w, img_h = pil_img.size

        scale = min(self.canvas_width / img_w, self.canvas_height / img_h)
        disp_w = int(img_w * scale)
        disp_h = int(img_h * scale)

        pil_img_resized = pil_img.resize((disp_w, disp_h), Image.LANCZOS)
        self.image_ref = ImageTk.PhotoImage(pil_img_resized)

        self.canvas.delete("all")

        offset_x = (self.canvas_width - disp_w) // 2
        offset_y = (self.canvas_height - disp_h) // 2

        self.canvas.create_image(
            self.canvas_width // 2,
            self.canvas_height // 2,
            image=self.image_ref,
            anchor=tk.CENTER,
        )

        n_boxes = 0
        if lbl_path.exists():
            with open(lbl_path) as f:
                lines = [line.strip() for line in f if line.strip()]
            for line in lines:
                parts = line.split()
                if len(parts) != 5:
                    continue
                _, xc, yc, w, h = map(float, parts)
                x1 = (xc - w / 2) * disp_w + offset_x
                y1 = (yc - h / 2) * disp_h + offset_y
                x2 = (xc + w / 2) * disp_w + offset_x
                y2 = (yc + h / 2) * disp_h + offset_y
                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    outline='lime', width=2,
                )
                n_boxes += 1

        total = len(self.images)
        name = img_path.name
        box_text = f"{n_boxes} box{'es' if n_boxes != 1 else ''}" if n_boxes > 0 else "background"
        self.counter_label.config(
            text=f"{self.current_index + 1} / {total}  —  {name}  ({box_text})"
        )

    def _next_image(self):
        """Go to the next image, if any."""
        if self.current_index < len(self.images) - 1:
            self.current_index += 1
            self._show_image()
            self._update_buttons()

    def _prev_image(self):
        """Go to the previous image, if any."""
        if self.current_index > 0:
            self.current_index -= 1
            self._show_image()
            self._update_buttons()

    def _update_buttons(self):
        """Enable Prev/Next only when there is an image in that direction."""
        self.prev_btn.config(
            state=tk.NORMAL if self.current_index > 0 else tk.DISABLED
        )
        self.next_btn.config(
            state=tk.NORMAL if self.current_index < len(self.images) - 1 else tk.DISABLED
        )

    def _bind_keys(self):
        """Left/a for the previous image, Right/d for the next."""
        self.root.bind("<Left>", lambda e: self._prev_image())
        self.root.bind("<Right>", lambda e: self._next_image())
        self.root.bind("a", lambda e: self._prev_image())
        self.root.bind("d", lambda e: self._next_image())


def main():
    """Parse --path and open the viewer."""
    parser = argparse.ArgumentParser(description="BBox Viewer for YOLO datasets")
    parser.add_argument(
        "--path",
        type=str,
        default=str(DATA_DIR / "correct-labels" / "train"),
        help="Path to dataset folder (must contain images/ and labels/)",
    )
    args = parser.parse_args()

    initial_path = Path(args.path).resolve()

    root = tk.Tk()
    BBoxViewer(root, initial_path)
    root.mainloop()


if __name__ == "__main__":
    main()