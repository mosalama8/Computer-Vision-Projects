import csv
import os


def append_row(path, row, fields):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


RESULT_FIELDS = ["image", "status", "length_mm", "width_mm", "area_mm2", "mm_per_px_object",
                 "sens_length_std_mm", "sens_width_std_mm", "ref_mode", "method", "blur_metric",
                 "reliability", "warnings", "error"]
