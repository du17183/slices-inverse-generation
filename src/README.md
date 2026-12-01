# Source layout

The exact historical code is stored with its stage. The method pages point to the frozen files. The [portable CPU replay](../scripts/replay_p115.py) and [tests](../tests/test_cpu.py) import the archived selector and mask modules. A second implementation of either algorithm is unnecessary for replay.
