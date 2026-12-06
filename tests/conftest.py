"""Test setup.

The retrieval logic only needs numpy and pandas. sentence-transformers and
transformers (with torch) are multi-GB installs used for model loading, which
the tests replace with a fake embedder. If they aren't installed, register
empty stand-ins so `app.legal_assistant` can be imported.
"""

import importlib.util
import sys
import types

for name, attr in (("sentence_transformers", "SentenceTransformer"), ("transformers", "pipeline")):
    if importlib.util.find_spec(name) is None:
        stub = types.ModuleType(name)
        setattr(stub, attr, None)
        sys.modules[name] = stub
