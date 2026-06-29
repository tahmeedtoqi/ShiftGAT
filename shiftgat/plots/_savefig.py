from shiftgat.common import *


def _savefig(save_dir, name):
    path = f"{save_dir}/{name}"
    plt.savefig(path, dpi=300, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    print(f"  Saved '{path}'")
    plt.show()
    plt.close()
