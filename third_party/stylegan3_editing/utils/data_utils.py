"""
Code adopted from pix2pixHD (https://github.com/NVIDIA/pix2pixHD/blob/master/data/image_folder.py)
"""
import os.path
from pathlib import Path

IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP', '.tiff'
]


def is_image_file(filename: Path):
    return any(str(filename).endswith(extension) for extension in IMG_EXTENSIONS)


def make_dataset(dir: Path, paths_filepath: Path = None):
    images = []
    assert dir.is_dir(), '%s is not a valid directory' % dir
    if paths_filepath is not None and paths_filepath.exists():
        with open(paths_filepath) as f:
            lines = f.readlines()
        for line in lines:
            # path = line.strip().split(' ')[0]
            path = line.strip().split('/')[-1]
            if not os.path.isfile(dir / path):
                print(f'File {dir / path} does not exist')
                continue
            # Skip images whose e4e latent already exists (resume support).
            skip_dir = os.environ.get('E4E_SKIP_EXISTING_DIR', '')
            if not (skip_dir and os.path.exists(os.path.join(skip_dir, path.split('/')[-1].replace('.jpg', '.pt')))):
                images.append(dir / path)
    else:
        for fname in dir.glob("**/*"):
            if is_image_file(fname):
                path = dir / fname
                images.append(path)
    return images
