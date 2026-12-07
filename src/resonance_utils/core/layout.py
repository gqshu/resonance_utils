"""On-disk layout shared by every generator (each named after the app type it builds).

    sources/<type>/...               inputs: references, seeds, batch lists (audio git-ignored)
    build/<type>/<id>/...            what `ss gen <type>` writes (one folder per build)
    deploy/packs/<type>/             what `ss deploy <type>` writes: the type's pack for the app
    deploy/packs/index.json          the packs present (rewritten whenever a pack is)
"""

import os


def type_dir(root, type_name):
    """<root>/<type>; root is the build or packs root the user passed."""
    return os.path.join(root, type_name)
