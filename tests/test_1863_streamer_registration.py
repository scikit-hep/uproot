# BSD 3-Clause License; see https://github.com/scikit-hep/uproot/blob/main/LICENSE

from __future__ import annotations

import subprocess
import sys


def test_streamer_registration_in_fresh_process():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import uproot; "
            "assert 'TStreamerInfo' in uproot.classes; "
            "uproot.reset_classes(); "
            "assert 'TStreamerInfo' in uproot.classes",
        ],
        check=True,
    )
