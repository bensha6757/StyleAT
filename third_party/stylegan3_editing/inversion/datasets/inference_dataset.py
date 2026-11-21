from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from utils import data_utils
from utils.common import get_identity_transform


class InferenceDataset(Dataset):

    def __init__(self, root: Path, landmarks_transforms_path: Path = None, transform=None, paths_filepath: Path = None, return_landmarks_transform=True):
        self.paths = sorted(data_utils.make_dataset(root, paths_filepath))
        self.landmarks_transforms = self._get_landmarks_transforms(landmarks_transforms_path)
        self.transform = transform
        self.return_landmarks_transform = return_landmarks_transform

    def __len__(self):
        return len(self.paths)

    def _get_landmarks_transforms(self, landmarks_transforms_path):
        if landmarks_transforms_path is not None:
            if not landmarks_transforms_path.exists():
                raise ValueError(f"Invalid path for landmarks transforms: {landmarks_transforms_path}")
            landmarks_transforms = np.load(landmarks_transforms_path, allow_pickle=True).item()
            # filter out images not appearing in landmarks transforms
            valid_files = list(landmarks_transforms.keys())
            self.paths = [f for f in self.paths if f.parent.name + '/' + f.name in valid_files]
        else:
            landmarks_transforms = None
        return landmarks_transforms

    def _get_transform(self, from_path):
        landmarks_transform = self.landmarks_transforms[from_path.parent.name + '/' + from_path.name][-1]
        return landmarks_transform

    def __getitem__(self, index):
        from_path = self.paths[index]
        from_im = Image.open(from_path).convert('RGB')
        if self.transform:
            from_im = self.transform(from_im)
        if self.return_landmarks_transform:
            if self.landmarks_transforms is not None:
                landmarks_transform = self._get_transform(from_path)
            else:
                landmarks_transform = get_identity_transform()
            return from_im, landmarks_transform
        else:
            return from_im
