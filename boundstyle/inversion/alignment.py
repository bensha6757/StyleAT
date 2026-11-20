"""FFHQ-style face alignment with dlib (from PTI, https://github.com/danielroich/PTI, MIT;
originally from the FFHQ dataset tools).  Used to prepare the 1024x1024 targets for W
optimisation and PTI.  ``landmarks_dict`` optionally disambiguates multi-face images.
"""
import numpy as np
import PIL
import PIL.Image
import scipy
import scipy.ndimage
import dlib

_LANCZOS = getattr(PIL.Image, "ANTIALIAS", None) or PIL.Image.LANCZOS  # ANTIALIAS == LANCZOS; removed in Pillow 10


def get_box_contains_most_points(boxes, lmks):
    max_points = 0
    box_contains_most_points = None
    for box in boxes:
        points = sum(1 for x, y in lmks if box.left() <= x <= box.right() and box.top() <= y <= box.bottom())
        if points > max_points:
            max_points = points
            box_contains_most_points = box
    return box_contains_most_points


def get_landmark(filepath, predictor, image_name=None, landmarks_dict=None):
    """get landmark with dlib
    :return: np.array shape=(68, 2)
    """
    detector = dlib.get_frontal_face_detector()
    img = dlib.load_rgb_image(filepath)
    dets = detector(img, 1)

    bbox = None
    if landmarks_dict is not None:
        if '#' in image_name:
            image_name = image_name.replace('#', '/')
        key = f'{image_name}.jpg'
        if key in landmarks_dict:
            gold_landmarks = landmarks_dict[key]
        elif f'msra/{key}' in landmarks_dict:
            gold_landmarks = landmarks_dict[f'msra/{key}']
        else:
            full_image_name = "_".join(image_name.split('_')[:-1]) + f'/{image_name}.jpg'
            gold_landmarks = landmarks_dict[full_image_name]
        bbox = get_box_contains_most_points(dets, gold_landmarks)
    else:
        closest_distance = float('inf')
        for box in dets:
            face_center = np.array([(box.left() + box.right()) / 2, (box.top() + box.bottom()) / 2])
            distance = np.linalg.norm(face_center - np.array(img.shape[1::-1]) / 2)
            if distance < closest_distance:
                closest_distance = distance
                bbox = box
    if bbox is None:
        raise ValueError(f'Failed to find bounding boxes on image: {filepath}')
    closest_face = predictor(img, bbox)
    t = list(closest_face.parts())
    a = []
    for tt in t:
        a.append([tt.x, tt.y])
    lm = np.array(a)
    return lm


IMG_EXTENSIONS = [
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP', '.tiff'
]

def get_image_extension(filename):
    for extension in IMG_EXTENSIONS:
        if filename.endswith(extension):
            return extension
    return None


def align_face(filepath, predictor, output_size, image_name=None, landmarks_dict=None):
    """
    :param filepath: str
    :return: PIL Image
    """
    if image_name is None:
        image_name = filepath.split('/')[-1]
        ext = get_image_extension(image_name)
        if ext is not None:
            image_name = image_name[:-len(ext)]
    lm = get_landmark(filepath, predictor, image_name, landmarks_dict)

    # lm_chin = lm[0: 17]  # left-right
    # lm_eyebrow_left = lm[17: 22]  # left-right
    # lm_eyebrow_right = lm[22: 27]  # left-right
    # lm_nose = lm[27: 31]  # top-down
    # lm_nostrils = lm[31: 36]  # top-down
    lm_eye_left = lm[36: 42]  # left-clockwise
    lm_eye_right = lm[42: 48]  # left-clockwise
    lm_mouth_outer = lm[48: 60]  # left-clockwise
    # lm_mouth_inner = lm[60: 68]  # left-clockwise

    # Calculate auxiliary vectors.
    eye_left = np.mean(lm_eye_left, axis=0)
    eye_right = np.mean(lm_eye_right, axis=0)
    eye_avg = (eye_left + eye_right) * 0.5
    eye_to_eye = eye_right - eye_left
    mouth_left = lm_mouth_outer[0]
    mouth_right = lm_mouth_outer[6]
    mouth_avg = (mouth_left + mouth_right) * 0.5
    eye_to_mouth = mouth_avg - eye_avg

    # Choose oriented crop rectangle.
    x = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    x /= np.hypot(*x)
    x *= max(np.hypot(*eye_to_eye) * 2.0, np.hypot(*eye_to_mouth) * 1.8)
    y = np.flipud(x) * [-1, 1]
    c = eye_avg + eye_to_mouth * 0.1
    quad = np.stack([c - x - y, c - x + y, c + x + y, c + x - y])
    qsize = np.hypot(*x) * 2

    # read image
    img = PIL.Image.open(filepath)

    transform_size = output_size
    enable_padding = True

    # Shrink.
    shrink = int(np.floor(qsize / output_size * 0.5))
    if shrink > 1:
        rsize = (int(np.rint(float(img.size[0]) / shrink)), int(np.rint(float(img.size[1]) / shrink)))
        img = img.resize(rsize, _LANCZOS)
        quad /= shrink
        qsize /= shrink

    # Crop.
    border = max(int(np.rint(qsize * 0.1)), 3)
    crop = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))),
            int(np.ceil(max(quad[:, 1]))))
    crop = (max(crop[0] - border, 0), max(crop[1] - border, 0), min(crop[2] + border, img.size[0]),
            min(crop[3] + border, img.size[1]))
    if crop[2] - crop[0] < img.size[0] or crop[3] - crop[1] < img.size[1]:
        img = img.crop(crop)
        quad -= crop[0:2]

    # Pad.
    pad = (int(np.floor(min(quad[:, 0]))), int(np.floor(min(quad[:, 1]))), int(np.ceil(max(quad[:, 0]))),
           int(np.ceil(max(quad[:, 1]))))
    pad = (max(-pad[0] + border, 0), max(-pad[1] + border, 0), max(pad[2] - img.size[0] + border, 0),
           max(pad[3] - img.size[1] + border, 0))
    if enable_padding and max(pad) > border - 4:
        pad = np.maximum(pad, int(np.rint(qsize * 0.3)))
        img = np.pad(np.float32(img), ((pad[1], pad[3]), (pad[0], pad[2]), (0, 0)), 'reflect')
        h, w, _ = img.shape
        y, x, _ = np.ogrid[:h, :w, :1]
        mask = np.maximum(1.0 - np.minimum(np.float32(x) / pad[0], np.float32(w - 1 - x) / pad[2]),
                          1.0 - np.minimum(np.float32(y) / pad[1], np.float32(h - 1 - y) / pad[3]))
        blur = qsize * 0.02
        img += (scipy.ndimage.gaussian_filter(img, [blur, blur, 0]) - img) * np.clip(mask * 3.0 + 1.0, 0.0, 1.0)
        img += (np.median(img, axis=(0, 1)) - img) * np.clip(mask, 0.0, 1.0)
        img = PIL.Image.fromarray(np.uint8(np.clip(np.rint(img), 0, 255)), 'RGB')
        quad += pad[:2]

    # Transform.
    img = img.transform((transform_size, transform_size), PIL.Image.QUAD, (quad + 0.5).flatten(), PIL.Image.BILINEAR)
    if output_size < transform_size:
        img = img.resize((output_size, output_size), _LANCZOS)

    # Return aligned image.
    return img
