# data/

This folder holds **your** photos. Nothing here ships with real coin data.

```
data/
├── reference_coins/            # used by scripts/calibrate_denominations.py
│   └── <denomination_id>/      # folder name == `id` in your config's denominations
│       ├── photo1.jpg          # coins of ONE denomination + the reference object
│       └── photo2.jpg
└── validation/                 # used by scripts/validate.py
    ├── ground_truth_template.csv
    ├── ground_truth.csv        # your copy, filled in by hand-counting
    └── *.jpg                   # photos you counted by hand
```

## Photo guidelines (both folders)

* Overhead, camera parallel to the table, same camera/zoom/distance if you can.
* Plain, matte, contrasting background; diffuse light, no hard shadows or glare.
* Reference object fully visible, lying flat, not touching any coin.
* Coins spread apart (no touching/overlap), not cut off by the frame edge.
* Reference photos: **only one denomination per photo**. Several coins per photo
  is fine - 3-5 photos with 3+ coins each already gives >= 9 measurements.
  Use both faces and a few different positions in the frame.

See the top-level README for the full workflow.
