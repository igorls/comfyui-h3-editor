"""H3 Editor. Relative imports only: ComfyUI owns the top-level name `nodes`."""

import os

from .h3_editor import editor_api
from .h3_editor.nodes import NODE_CLASS_MAPPINGS as TAKE_NODES
from .h3_editor.nodes import NODE_DISPLAY_NAME_MAPPINGS as TAKE_NAMES
from .h3_editor.preview import NODE_CLASS_MAPPINGS as PREVIEW_NODES
from .h3_editor.preview import NODE_DISPLAY_NAME_MAPPINGS as PREVIEW_NAMES

NODE_CLASS_MAPPINGS = {**TAKE_NODES, **PREVIEW_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {**TAKE_NAMES, **PREVIEW_NAMES}
WEB_DIRECTORY = "./web"

editor_api.install()

if os.path.exists(os.path.join(os.path.dirname(__file__), "dev.enable")):
    from .h3_editor.dev_reload import install

    install(f"{__name__}.h3_editor")

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
