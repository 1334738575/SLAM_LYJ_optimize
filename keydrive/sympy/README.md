# SymPy Code Generation

Definitions are Python files. One Python file generates one C++ header.

- `sympy/variables/Foo.py` generates `Variable/generated/<ClassName>.h`
- `sympy/factors/Bar.py` generates `Factor/generated/<ClassName>.h`

Each file must define `define()`.

Variable example:

```python
def define():
    return {
        "name": "OptVarGeneratedPoseEuler",
        "kind": "pose_euler",
        "dim": 6,
    }
```

`kind="pose_euler"` stores `[roll, pitch, yaw, tx, ty, tz]`.

Factor example:

```python
import sympy as sp


def define():
    px, py, pz, qx, qy, qz, mx, my, mz = sp.symbols("px py pz qx qy qz mx my mz")
    return {
        "name": "OptFactorGeneratedPointDelta",
        "includes": [
            "Variable/generated/OptVarGeneratedPoint3.h",
        ],
        "variables": [
            {"type": "OptVarGeneratedPoint3", "symbols": ["px", "py", "pz"]},
            {"type": "OptVarGeneratedPoint3", "symbols": ["qx", "qy", "qz"]},
        ],
        "parameters": ["mx", "my", "mz"],
        "residual": [
            qx - px - mx,
            qy - py - my,
            qz - pz - mz,
        ],
    }
```

Include generated classes directly:

```cpp
#include "Variable/generated/OptVarGeneratedPoseEuler.h"
#include "Factor/generated/OptFactorGeneratedPointDelta.h"
```
