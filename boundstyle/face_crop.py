"""Face detection, 106-point landmarks and ArcFace-style cropping (FaceX-Zoo face_sdk).

The cropper used inside the attack is differentiable (kornia ``warp_affine``) so that
gradients flow from the face-recognition model back into the StyleGAN latent.
The landmark detection itself is not differentiable; it only provides the affine matrix.
"""
import cv2
import numpy as np
import yaml

from boundstyle import paths

from facexzoo_sdk.core.model_loader.face_detection.FaceDetModelLoader import FaceDetModelLoader  # noqa: E402
from facexzoo_sdk.core.model_handler.face_detection.FaceDetModelHandler import FaceDetModelHandler  # noqa: E402
from facexzoo_sdk.core.model_loader.face_alignment.FaceAlignModelLoader import FaceAlignModelLoader  # noqa: E402
from facexzoo_sdk.core.model_handler.face_alignment.FaceAlignModelHandler import FaceAlignModelHandler  # noqa: E402
from facexzoo_sdk.core.image_cropper.arcface_cropper.FaceRecImageCropper import (  # noqa: E402
    FaceRecImageCropper, FaceRecImageCropperTorch)


class FaceNotDetected(Exception):
    pass


class LandmarkDetector:
    """RetinaFace detector + PFLD 106-point landmarks.  Picks the face closest to the image centre."""

    def __init__(self, device='cuda:0', scene='non-mask'):
        with open(paths.FACEXZOO_SDK_CONF) as f:
            model_conf = yaml.safe_load(f)
        det_model, det_cfg = FaceDetModelLoader(
            paths.FACEXZOO_SDK_MODELS, 'face_detection', model_conf[scene]['face_detection']).load_model()
        self.detector = FaceDetModelHandler(det_model, device, det_cfg)
        align_model, align_cfg = FaceAlignModelLoader(
            paths.FACEXZOO_SDK_MODELS, 'face_alignment', model_conf[scene]['face_alignment']).load_model()
        self.aligner = FaceAlignModelHandler(align_model, device, align_cfg)

    def __call__(self, image, is_rgb=True, reference_points=None):
        """Return 212 floats (106 x/y landmarks) for an HWC uint8 image.

        The face closest to the image centre is used, or, if ``reference_points`` ([(x, y), ...], e.g.
        annotated landmarks of the subject) is given, the detected box containing most of them.
        """
        if is_rgb:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        bboxes = self.detector.inference_on_image(image)
        if len(bboxes) == 0:
            raise FaceNotDetected('no face detected')
        best = None
        if reference_points is not None:
            best_count = 0
            for box in bboxes:
                count = sum(1 for x, y in reference_points if box[0] <= x <= box[2] and box[1] <= y <= box[3])
                if count > best_count:
                    best, best_count = box, count
            if best is None:
                raise FaceNotDetected('no detected face contains the reference points')
        else:
            cx, cy = image.shape[1] / 2, image.shape[0] / 2
            best_dist = float('inf')
            for box in bboxes:
                x, y, w, h = box[0], box[1], box[2] - box[0], box[3] - box[1]
                dist = ((cx - (x + w / 2)) ** 2 + (cy - (y + h / 2)) ** 2) ** 0.5
                if dist < best_dist:
                    best, best_dist = box, dist
        det = np.asarray(list(map(int, best[:4])), dtype=np.int32)
        landmarks = self.aligner.inference_on_image(image, det)
        if len(landmarks) == 0:
            raise FaceNotDetected('no landmarks')
        flat = []
        for (x, y) in landmarks.astype(np.int32):
            flat.extend((x, y))
        return [float(v) for v in flat]


def crop_mode(image_size):
    return 'arcface' if image_size == 112 else '224crop'


class TorchFaceCropper:
    """Differentiable crop of a CHW float tensor given 106-point landmarks."""

    def __init__(self, image_size=112):
        self.cropper = FaceRecImageCropperTorch()
        self.image_size = image_size

    def __call__(self, image_chw, landmarks):
        return self.cropper.crop_image_by_mat(image=image_chw.unsqueeze(0), landmarks=landmarks,
                                              image_size=self.image_size, mode=crop_mode(self.image_size))


class NumpyFaceCropper:
    """cv2 crop of an HWC uint8 image (used to prepare clean crops)."""

    def __init__(self, image_size=112):
        self.cropper = FaceRecImageCropper()
        self.image_size = image_size

    def __call__(self, image_hwc, landmarks):
        return self.cropper.crop_image_by_mat(image_hwc, landmarks, image_size=self.image_size,
                                              mode=crop_mode(self.image_size))
