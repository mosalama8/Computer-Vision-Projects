"""Compare measured sizes against ruler/caliper ground truth.

  python evaluate.py --results outputs/results.csv --truth data/ground_truth.csv
Optional segmentation scores (hand-drawn masks on outputs/<name>/undistorted.png):
  python evaluate.py ... --masks-dir data/masks
ground_truth.csv columns: image,gt_length_mm,gt_width_mm,notes   (image = photo file name without extension)
Several objects per photo (measure_multi.py): add an `id` column (the #number on annotated.png) and use
  python evaluate.py --results outputs/results_multi.csv --truth data/ground_truth_multi.csv
"""
import argparse
import csv
import os

import numpy as np


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def stats(meas, gt):
    meas, gt = np.asarray(meas, float), np.asarray(gt, float)
    e = meas - gt
    n = len(e)
    sd = float(np.std(e, ddof=1)) if n > 1 else float("nan")
    out = {"n": n, "bias_mm": float(e.mean()), "MAE_mm": float(np.abs(e).mean()),
           "RMSE_mm": float(np.sqrt((e ** 2).mean())), "SD_error_mm": sd,
           "MAPE_pct": float((np.abs(e) / gt).mean() * 100), "max_abs_err_mm": float(np.abs(e).max()),
           "LoA_low_mm": float(e.mean() - 1.96 * sd) if n > 1 else float("nan"),
           "LoA_high_mm": float(e.mean() + 1.96 * sd) if n > 1 else float("nan")}
    out["slope"] = float(np.polyfit(gt, meas, 1)[0]) if n >= 3 else float("nan")
    return out, e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="outputs/results.csv")
    ap.add_argument("--truth", default="data/ground_truth.csv")
    ap.add_argument("--out", default="outputs/evaluation")
    ap.add_argument("--masks-dir")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    def key(r):
        return (r["image"], r["id"]) if r.get("id") not in (None, "") else (r["image"], "")

    res = {}
    for r in read_csv(a.results):  # last row per image (and object id) wins
        res[key(r)] = r
    rows = []
    for t in read_csv(a.truth):
        r = res.get(key(t))
        if r is None or r.get("status", "ok") != "ok" or not r.get("length_mm"):
            print(f"skip {t['image']} {t.get('id', '')}: no successful measurement")
            continue
        rows.append((t["image"] + (f"#{t['id']}" if t.get("id") else ""), float(r["length_mm"]), float(t["gt_length_mm"]),
                     float(r["width_mm"]), float(t["gt_width_mm"])))
    if not rows:
        print("No matching rows. Check image names in ground_truth.csv.")
        return
    names = [r[0] for r in rows]
    summary = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))
    for k, (label, mi, gi) in enumerate([("length", 1, 2), ("width", 3, 4)]):
        m = [r[mi] for r in rows]
        g = [r[gi] for r in rows]
        s, e = stats(m, g)
        s["metric"] = label
        summary.append(s)
        lim = [min(g + m) * 0.95, max(g + m) * 1.05]
        ax[0, k].scatter(g, m)
        ax[0, k].plot(lim, lim, "k--", lw=1)
        ax[0, k].set(title=f"{label}: measured vs ruler", xlabel="ruler (mm)", ylabel="image-based (mm)")
        mean = (np.array(m) + np.array(g)) / 2
        ax[1, k].scatter(mean, e)
        ax[1, k].axhline(s["bias_mm"], color="r")
        if s["n"] > 1:
            ax[1, k].axhline(s["LoA_low_mm"], color="gray", ls="--")
            ax[1, k].axhline(s["LoA_high_mm"], color="gray", ls="--")
        ax[1, k].set(title=f"{label}: Bland-Altman (bias solid, 95% limits dashed)", xlabel="mean (mm)",
                     ylabel="error = measured - ruler (mm)")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "error_plots.png"), dpi=130)
    keys = ["metric", "n", "bias_mm", "MAE_mm", "RMSE_mm", "SD_error_mm", "MAPE_pct", "max_abs_err_mm",
            "LoA_low_mm", "LoA_high_mm", "slope"]
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(a.out, "per_item_errors.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "meas_length", "gt_length", "err_length", "meas_width", "gt_width", "err_width"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], round(r[1] - r[2], 3), r[3], r[4], round(r[3] - r[4], 3)])
    print(f"{'metric':8s}" + "".join(f"{k:>16s}" for k in keys[1:]))
    for s in summary:
        print(f"{s['metric']:8s}" + "".join(f"{s[k]:16.3f}" for k in keys[1:]))
    print(f"Saved to {a.out}/ (summary.csv, per_item_errors.csv, error_plots.png)")

    if a.masks_dir:
        import cv2
        ious = []
        for n in names:
            gp, pp = os.path.join(a.masks_dir, n + ".png"), os.path.join("outputs", n, "mask.png")
            if not (os.path.isfile(gp) and os.path.isfile(pp)):
                continue
            g = cv2.imread(gp, 0) > 127
            p = cv2.imread(pp, 0) > 127
            if g.shape != p.shape:
                print(f"mask size mismatch for {n}; draw it on outputs/{n}/undistorted.png")
                continue
            inter, union = (g & p).sum(), (g | p).sum()
            ious.append((n, inter / union, 2 * inter / (g.sum() + p.sum())))
        for n, i, d in ious:
            print(f"segmentation {n}: IoU={i:.3f} Dice={d:.3f}")
        if ious:
            print(f"mean IoU={np.mean([i for _, i, _ in ious]):.3f} over {len(ious)} masks")


if __name__ == "__main__":
    main()
