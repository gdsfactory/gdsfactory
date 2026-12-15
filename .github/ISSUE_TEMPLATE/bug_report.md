---
name: Bug report
about: Report a reproducible problem in gdsfactory
labels: bug
---

<!-- Report security issues privately to security@gdsfactory.com instead. -->

**What happened, and what did you expect?**

**Minimal reproduction**

Include runnable code, the command you ran and the complete traceback. For
geometry differences, include the expected and actual dimensions or screenshots.
If using a custom PDK, try reproducing with the generic PDK. Do not attach
proprietary layouts or credentials.

**Environment**

Include your installation command, PDK version and the output of:

```python
import platform
import sys
from importlib.metadata import version

print(platform.platform(), platform.machine())
print(sys.version, sys.executable)
print("gdsfactory", version("gdsfactory"))
```

**Regression?** Which version last worked? If migrating from gdsfactory9,
please mention whether the same example works there.
