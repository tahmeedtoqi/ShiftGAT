from shiftgat.common import *
from shiftgat.conformer_cache._embed_one import _embed_one


def build_conformer_cache(df_clean, cache_path, n_workers=None):
    if os.path.exists(cache_path):
        print(f"Conformer cache already exists at '{cache_path}'. Skipping build.")
        return
    n_workers = n_workers or multiprocessing.cpu_count()
    mols      = list(enumerate(df_clean["Molecule"].tolist()))
    total     = len(mols)
    print(f"\n{'═'*60}\n  BUILDING CONFORMER CACHE\n"
          f"  {total} molecules  |  {n_workers} CPU workers\n{'═'*60}")
    cache = {}
    with multiprocessing.Pool(processes=n_workers) as pool:
        with tqdm(total=total, desc="  Embedding", unit="mol",
                  ncols=70, dynamic_ncols=True) as pbar:
            for idx, mol_h in pool.imap_unordered(_embed_one, mols, chunksize=32):
                cache[idx] = mol_h
                pbar.update(1)
    success = sum(1 for v in cache.values() if v is not None)
    print(f"\n  {success}/{total} molecules embedded ({100*success/total:.1f}%)")
    with open(cache_path, "wb") as f:
        pickle.dump(cache, f, protocol=4)
    print(f"  Saved cache → '{cache_path}' "
          f"({os.path.getsize(cache_path)/1e6:.1f} MB)\n")
