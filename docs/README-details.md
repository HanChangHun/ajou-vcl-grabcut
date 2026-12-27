# GrabCut implementation and tests

[GrabCut-Qt](../README.md) was an individual project at Ajou University's Visual Computing Lab in winter 2019.

## Editing a mask

Start `python grabcut_qt.py` from the repository root, open an image and draw a rectangle or mark foreground and background pixels. Each iteration uses the previous mask. If a step leaves only one class, the app keeps the editable selection so you can correct it. **Erase** resets the selection.

A successful run writes `temp_mask.jpg` and `temp_result.jpg` in the working directory. Save copies before running another pass if you need to keep those files.

![GrabCut-Qt example](../images/desc.jpg)

## Offline regression tests

Install pytest, NumPy, SciPy and scikit-learn. Run the [tests](../tests/) from the repository root.

```sh
python -B -m pytest -q tests
```

The tests use array fixtures and simulated GUI and graph objects. They check the values sent to the graph without running a real PyMaxflow solve. Corrected per-pixel Gaussian scores, floating-point capacities and signed differences between valid neighbors can change the results compared with the original code.

## References

- [GrabCut paper](../siggraph04-grabcut.pdf) · [Online copy](http://cvg.ethz.ch/teaching/cvl/2012/grabcut-siggraph04.pdf)
- [ahaque's CS231B project](https://github.com/ahaque/cs231b/tree/master/project1)
- [ahckjhckxz's GrabCut border matting](https://github.com/ahckjhckxz/grabcut-bordermatting)
