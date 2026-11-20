"""Run a vendored stylegan3-editing script with the right import path.

    python scripts/sg3_tool.py align  --root_path ... --paths_filepath ...     # SG3/FFHQ face alignment
    python scripts/sg3_tool.py encode --data_path ... --output_path ... ...    # ReStyle-e4e inversion

All arguments after the sub-command are forwarded unchanged (pyrallis-style ``--key value``).
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from boundstyle import paths  # noqa: E402

TOOLS = {
    'align': os.path.join('prepare_data', 'preparing_faces_parallel.py'),
    'encode': os.path.join('inversion', 'scripts', 'inference_iterative.py'),
}

if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in TOOLS:
        sys.exit(f'usage: {sys.argv[0]} {{{"|".join(TOOLS)}}} [args...]')
    paths.add_stylegan3_editing()
    script = os.path.join(paths.STYLEGAN3_EDITING, TOOLS[sys.argv[1]])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name='__main__')
