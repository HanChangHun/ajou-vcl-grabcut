# GrabCut-Qt

2019-Winter Ajou University Visual Computing Lab. Individual Project

This is a Python implementation of [GrabCut](http://cvg.ethz.ch/teaching/cvl/2012/grabcut-siggraph04.pdf).

The interactive application uses Python, NumPy, scikit-learn, PyMaxflow, OpenCV and PyQt5.

I refer to this code. 

https://github.com/ahaque/cs231b/tree/master/project1

https://github.com/ahckjhckxz/grabcut-bordermatting



Run the application from the repository root:

    python grabcut_qt.py

Select a rectangle or mark foreground and background pixels before running.
Each pass uses the preceding mask. Erase clears the selection. A step that
leaves only one class stops without replacing the editable mask.

For offline regression checks, use pytest, NumPy, SciPy and scikit-learn:

    python -B -m pytest -q tests

The tests use array fixtures and simulated GUI and graph objects. They check
the values sent to the graph, not an actual PyMaxflow solve. The corrected
per-pixel Gaussian scores, floating-point capacities and signed differences
over valid neighbor pairs can change results compared with the original code.

![image](images/desc.jpg)