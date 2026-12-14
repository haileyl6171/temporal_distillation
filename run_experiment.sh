#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python=.venv/bin/python
if [[ ! -x $python ]]; then python=python3; fi
if [[ $# == 1 && $1 == --smoke ]]; then
    export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
    exec "${SMOKE_PYTHON:-$python}" -m pytest -q \
        temporal_distillation/tests/test_pipeline.py::test_generate_resume_evaluate \
        temporal_distillation/tests/test_student.py::test_fixed_student_workflow \
        temporal_distillation/tests/test_launcher.py
fi
exec "$python" -m temporal_distillation.launch "$@"
