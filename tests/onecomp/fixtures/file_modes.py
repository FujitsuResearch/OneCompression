"""File-mode expectations for archive privacy tests.

Owner-only mode bits describe access only on POSIX. On Windows, NTFS ACLs
govern access and ``st_mode`` always reports 0o666/0o777, so mode assertions
there would test the platform rather than the code.
"""

import os

import pytest

POSIX_MODES = os.name == "posix"

requires_posix_modes = pytest.mark.skipif(
    not POSIX_MODES, reason="file mode bits describe access only on POSIX"
)
