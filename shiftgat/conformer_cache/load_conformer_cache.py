from shiftgat.common import *


def load_conformer_cache(cache_path):
    print(f"Loading conformer cache from '{cache_path}' ...")
    try:
        with open(cache_path, "rb") as f:
            cache = pickle.load(f)
        print(f"  ✓ Loaded {len(cache)} entries.")
        return cache
    except (RuntimeError, Exception) as e:
        print(f"  ✗ Failed to load cache: {e}")
        print(f"    This usually means the .pkl was built with a different RDKit version.")
        return None
