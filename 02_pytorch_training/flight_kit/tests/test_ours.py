"""sf_deploy_ours additions: compressed-state decoding and the warped reference clock (no hardware).
Run: python tests/test_ours.py"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), os.pardir))
from sfdeploy.backends.cflib_backend import quat_compress, quat_decompress  # noqa: E402
from sfdeploy.trajectories import make_reference  # noqa: E402
from sfdeploy.obs import quat_axes  # noqa: E402


def test_quat_roundtrip():
    g = torch.Generator().manual_seed(0)
    worst = 0.0
    for _ in range(20000):
        q = torch.randn(4, generator=g)
        q = q / q.norm()
        d = torch.tensor(quat_decompress(quat_compress(q.tolist())))
        # same rotation (q and -q): compare rotation-matrix columns
        worst = max(worst, float((quat_axes(d) - quat_axes(q)).abs().max()))
    assert worst < 5e-3, worst          # 9-bit components: ~0.2 deg
    print(f"ok  compressed quaternion round trip, worst rotation-matrix error {worst:.1e}")


def test_known_identity():
    assert quat_decompress(quat_compress([1.0, 0.0, 0.0, 0.0])) == [1.0, 0.0, 0.0, 0.0]
    print("ok  identity quaternion")


def test_warped_clock():
    ref = make_reference("fig8_normal", origin=(2.52, 3.3, 1.0))
    for k in (0, 7, 123, 999):
        assert torch.equal(ref.future_warped(float(k), 1.0, 0.01), ref.future(k, 0.01))
    f0 = ref.future_warped(0.0, 0.0, 0.01)
    assert float((f0 - f0[0]).abs().max()) == 0.0            # rate 0: all look-ahead points = start point
    print("ok  warped reference clock (rate 1 == authors' future(), rate 0 == static start)")


if __name__ == "__main__":
    test_quat_roundtrip()
    test_known_identity()
    test_warped_clock()
