"""Single-line progress messages for terminal output and Studio job logs."""


def progress_line(label, completed, total, detail=""):
    width = 20
    filled = width * completed // total if total else 0
    percent = 100 * completed // total if total else 0
    bar = "=" * filled + "." * (width - filled)
    return f"[{label}] [{bar}] {percent:3d}% {completed}/{total} complete" + (f" | {detail}" if detail else "")


def sample_detail(index, param, loaded, seconds, subset=None):
    tag = f" ({subset})" if subset else ""
    values = " ".join(str(param).split())
    status = "loaded from checkpoint" if loaded else f"solved in {seconds:.1f} s"
    return f"sample {index + 1}{tag}, params={values} | {status}"


def sample_subset(train_mask, test_mask, index):
    if train_mask[index]:
        return "train"
    return "test" if test_mask[index] else "validation"
