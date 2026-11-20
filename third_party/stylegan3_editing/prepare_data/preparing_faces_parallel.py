import json
import math
import multiprocessing as mp
import sys
import time
from functools import partial
from pathlib import Path

import pyrallis

import dlib
from dataclasses import dataclass

from configs.paths_config import model_paths
from utils.alignment_utils import align_face, crop_face

SHAPE_PREDICTOR_PATH = model_paths["shape_predictor"]


@dataclass
class Options:
    # Number of threads to run in parallel
    num_threads: int = 1
    # Path to raw data
    root_path: str = ""
    # Should be 'align' / 'crop'
    mode: str = "align"
    # In case of cropping, amount of random shifting to perform
    random_shift: float = 0.05
    # Relative paths to files to process
    paths_filepath: str = ""
    # Path to landmarks json file
    lms_json_file_path: str = ""


def chunks(lst, n):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def extract_on_paths(file_paths, args: Options, landmarks_dict):
    predictor = dlib.shape_predictor(str(SHAPE_PREDICTOR_PATH))
    detector = dlib.get_frontal_face_detector()
    pid = mp.current_process().name
    print(f'\t{pid} is starting to extract on #{len(file_paths)} images')
    tot_count = len(file_paths)
    count = 0
    for file_path, res_path, file_name in file_paths:
        count += 1
        if count % 100 == 0:
            print(f'{pid} done with {count}/{tot_count}')
        try:
            if landmarks_dict is not None:
                if file_name not in landmarks_dict:
                    full_image_name = "_".join(file_name.split('_')[:-1]) + f'/{file_name}'
                    main_person_landmarks = landmarks_dict[full_image_name]
                else:
                    main_person_landmarks = landmarks_dict[file_name]
            else:
                main_person_landmarks = None
            if args.mode == "align":
                res = align_face(file_path, detector, predictor, main_person_landmarks=main_person_landmarks)
            else:
                res = crop_face(file_path, detector, predictor, random_shift=args.random_shift, main_person_landmarks=main_person_landmarks)
            res = res.convert('RGB')
        except Exception as e:
            print(f'Failed to process {file_path} due to: {e}')
            continue
        Path(res_path).parent.mkdir(exist_ok=True, parents=True)
        res.save(res_path)
    print('\tDone!')


@pyrallis.wrap()
def run(args: Options):
    assert args.mode in ["align", "crop"], "Expected extractions mode to be one of 'align' or 'crop'"

    root_path = Path(args.root_path)
    out_crops_path = root_path.parent / Path(root_path.name + "_" + args.mode + "ed_sg3")
    if not out_crops_path.exists():
        out_crops_path.mkdir(exist_ok=True, parents=True)

    file_paths = []
    if len(args.paths_filepath) > 0 and Path(args.paths_filepath).exists():
        with open(args.paths_filepath) as f:
            for line in f:
                # file_path = Path(line.strip().split(' ')[0])
                file_path = Path(line.strip())
                res_path = out_crops_path / Path(str(file_path).split('/')[-1])
                if not res_path.exists():
                    file_paths.append((str(root_path / file_path), str(res_path), str(file_path)))
    else:
        for file in root_path.iterdir():
            res_path = out_crops_path / file.name
            file_paths.append((str(file), str(res_path), file.name))

    print(f'number of files to process: {len(file_paths)}')
    file_chunks = list(chunks(file_paths, int(math.ceil(len(file_paths) / args.num_threads))))
    print(len(file_chunks))
    pool = mp.Pool(args.num_threads)
    print(f'Running on {len(file_paths)} paths\nHere we goooo')
    tic = time.time()
    landmarks_dict = None
    if len(args.lms_json_file_path) > 0:
        with open(args.lms_json_file_path, 'r') as file:
            landmarks_dict = json.load(file)
    pool.map(partial(extract_on_paths, args=args, landmarks_dict=landmarks_dict), file_chunks)
    toc = time.time()
    print(f'Mischief managed in {tic - toc}s')


if __name__ == '__main__':
    run()
