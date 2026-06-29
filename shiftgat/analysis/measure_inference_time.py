from shiftgat.common import *
from shiftgat.analysis._sync_if_cuda import _sync_if_cuda


def measure_inference_time(model, dataset, test_idxs, device, save_dir,
                           batch_sizes=(1, 32, 200), n_warmup=5,
                           n_batches=20):
    """
    Report forward-pass timing for single-molecule latency and batched throughput.

    The measurement excludes conformer generation and feature extraction because
    those are preprocessing/cache costs, not model forward-pass latency.
    """
    model.eval()
    rows = []
    sample_count = min(len(test_idxs), max(batch_sizes) * (n_warmup + n_batches))
    sample_idxs = list(test_idxs[:sample_count])

    print(f"\n  Inference timing ({DEVICE}, forward pass only):")
    print(f"  {'Batch':>7} {'Batches':>8} {'Median ms/batch':>16} "
          f"{'Median us/mol':>15} {'Mol/s':>12}")
    print(f"  {'-'*66}")

    with torch.no_grad():
        for batch_size in batch_sizes:
            loader = DataLoader(dataset[sample_idxs], batch_size=batch_size,
                                shuffle=False, num_workers=0, pin_memory=True)
            batch_times_ms = []
            per_mol_us = []
            mol_per_sec = []

            for bi, batch in enumerate(loader):
                if bi >= n_warmup + n_batches:
                    break
                batch = batch.to(device)
                _sync_if_cuda(device)
                t0 = time.perf_counter()
                _ = model(batch)
                _sync_if_cuda(device)
                elapsed = time.perf_counter() - t0

                if bi < n_warmup:
                    continue

                n_graphs = int(getattr(batch, "num_graphs", batch_size))
                batch_times_ms.append(elapsed * 1e3)
                per_mol_us.append(elapsed * 1e6 / max(n_graphs, 1))
                mol_per_sec.append(n_graphs / elapsed if elapsed > 0 else float("inf"))

            if not batch_times_ms:
                continue

            row = {
                "batch_size": int(batch_size),
                "measured_batches": int(len(batch_times_ms)),
                "median_ms_per_batch": float(np.median(batch_times_ms)),
                "p95_ms_per_batch": float(np.percentile(batch_times_ms, 95)),
                "median_us_per_molecule": float(np.median(per_mol_us)),
                "p95_us_per_molecule": float(np.percentile(per_mol_us, 95)),
                "median_molecules_per_second": float(np.median(mol_per_sec)),
            }
            rows.append(row)
            print(f"  {row['batch_size']:>7} {row['measured_batches']:>8} "
                  f"{row['median_ms_per_batch']:>16.3f} "
                  f"{row['median_us_per_molecule']:>15.1f} "
                  f"{row['median_molecules_per_second']:>12.1f}")

    csv_path = os.path.join(save_dir, "inference_timing.csv")
    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print("    Timing note: batch=1 is latency; larger batches report "
              "throughput-oriented per-molecule cost.")
        print(f"    Saved timing table -> '{csv_path}'")
    return rows
