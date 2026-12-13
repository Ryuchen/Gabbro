import sys
from importlib.util import spec_from_file_location
from pathlib import Path

import pytest


class OriginalKernel:
    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname == "omlx.patches.qwen35_gdn_verify_fused":
            return spec_from_file_location(
                fullname, Path(__file__).parent / "before/qwen35_gdn_verify_fused.py"
            )


sys.meta_path.insert(0, OriginalKernel())
sys.exit(pytest.main(sys.argv[1:]))
