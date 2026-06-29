from shiftgat.common import *
from shiftgat.training._progress_bar import _progress_bar


def _print_status(segment, seed, seed_num, total_seeds, epoch, total_epochs,
                  loss, val_mae, best_mae, lr, patience_ctr, patience_max,
                  end='\r'):
    """Print a single compact status line that overwrites itself."""
    bar = _progress_bar(epoch, total_epochs, width=15)
    lr_str = f"{lr:.1e}"
    line = (f"  [{segment}] seed {seed} ({seed_num}/{total_seeds}) │ "
            f"ep {epoch:>3}/{total_epochs} {bar} │ "
            f"loss {loss:.4f} │ val {val_mae:.4f} │ "
            f"best {best_mae:.4f} │ lr {lr_str} │ "
            f"pat {patience_ctr}/{patience_max}")
    # Pad with spaces to clear any previous longer line
    sys.stdout.write(f"\r{line:<120}")
    sys.stdout.flush()
    if end == '\n':
        sys.stdout.write('\n')
        sys.stdout.flush()
