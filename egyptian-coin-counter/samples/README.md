# samples/

`demo_synthetic.png` is **drawn by code** (`scripts/make_demo_image.py`). It contains no
real Egyptian coins, and its "denominations" (Demo-A/B/C) are made up. It exists so you
can try the pipeline and UI immediately:

```bash
python -m coincounter.cli samples/demo_synthetic.png --config config/demo.yaml
```

Put your own real photos anywhere you like (they are not committed if you keep them under
`data/`); this folder is only for the synthetic demo.
