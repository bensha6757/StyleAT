import sys
from pathlib import Path
from typing import Optional, List

import dlib
import numpy as np
from tqdm import tqdm

from utils.alignment_utils import get_stylegan_transform
from configs.paths_config import model_paths


class LandmarksHandler:
    """
    Computes the landmarks-based transforms between the given aligned and cropped video frames. If the landmarks
    have already been saved to the given `landmarks_transforms_path`, simply load and return them. If they have not
    been saved yet, save them to the `landmarks_transforms_path` for next time.
    """

    def __init__(self, output_path: Path, landmarks_transforms_path: Optional[Path] = None):
        if landmarks_transforms_path is None:
            landmarks_transforms_path = output_path / "landmarks_transforms.npy"
        self.landmarks_transforms_path = landmarks_transforms_path
        self.landmarks_transforms = {}
        if self.landmarks_transforms_path.exists():
            self.landmarks_transforms = np.load(str(self.landmarks_transforms_path), allow_pickle=True).item()

    def get_landmarks_transforms(self, input_paths=None, cropped_frames_path: Path = None,
                                 aligned_frames_path: Path = None, force_computing: bool = False):
        if self.landmarks_transforms_path is None:
            return None
        else:
            if (not self.landmarks_transforms_path.exists()) or force_computing:
                self.compute_landmarks_transforms(input_paths,
                                                  cropped_frames_path,
                                                  aligned_frames_path)
                np.save(str(self.landmarks_transforms_path), self.landmarks_transforms)
            return self.landmarks_transforms

    def compute_landmarks_transforms(self, input_paths, cropped_frames_path: Path, aligned_frames_path: Path):
        print("Computing landmarks transforms...")
        detector = dlib.get_frontal_face_detector()
        predictor = dlib.shape_predictor(str(model_paths['shape_predictor']))
        for img_name in tqdm(input_paths):
            cropped_path = cropped_frames_path / img_name
            aligned_path = aligned_frames_path / img_name
            if not cropped_path.exists() or not aligned_path.exists():
                print(f"one of cropped or aligned don't exist: {cropped_path}")
                continue
            res = get_stylegan_transform(str(cropped_path), str(aligned_path), detector, predictor)
            if res is None:
                print(f"Failed on: {cropped_path}")
                continue
            else:
                rotation_angle, translation, transform, inverse_transform = res
                self.landmarks_transforms[img_name] = (rotation_angle, translation, transform, inverse_transform)
            # save landmarks every 1000 images
            if len(self.landmarks_transforms) % 1000 == 0:
                np.save(str(self.landmarks_transforms_path), self.landmarks_transforms)
