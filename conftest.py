"""Root conftest — ensures the path bootstrap runs before tests import modules.

pytest imports the rootdir conftest before collecting tests, so importing
``app_paths`` here makes every source package folder discoverable for the
flat absolute-import style used across the suite.
"""

import app_paths  # noqa: F401  (import side effect: installs sys.path entries)
