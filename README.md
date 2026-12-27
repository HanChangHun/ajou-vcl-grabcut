# GrabCut-Qt

An interactive Python app for separating foreground objects from the background with [GrabCut](siggraph04-grabcut.pdf).

Install NumPy, scikit-learn, PyMaxflow, OpenCV and PyQt5. From the repository root, run `python grabcut_qt.py`.

Draw a rectangle around the subject or mark foreground and background pixels, then run GrabCut. Each pass refines the previous mask. Use **Erase** to start over.

[Example](images/desc.jpg) · [Implementation references and tests](docs/README-details.md)
