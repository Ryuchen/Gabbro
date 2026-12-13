import sys
import pytest
from omlx.patches import qwen35_gdn_prework as pre
from omlx.patches import qwen35_gdn_verify_fused as replay

pre._QWEN4_DECODE_HEADER=pre._QWEN4_DECODE_HEADER.replace('metal::precise::exp(float(neg_abs))','metal::exp(float(neg_abs))')
replay._HELPERS=replay._HELPERS.replace('metal::precise::exp(static_cast<float>(lo - hi))','metal::exp(static_cast<float>(lo - hi))').replace('metal::precise::log(xp1)','metal::log(xp1)')
sys.exit(pytest.main(sys.argv[1:]))
