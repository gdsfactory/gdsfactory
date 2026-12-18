# install

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

3 mirrored callable(s) · 3 with runnable examples.

## `gdsfactory.install.copy`

```python
def copy(src: Path, dest: Path) -> None
```

*Source: [`python/gdsfactory/install.py:76`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/install.py#L76)*

Copy `src` to `dest`, overwriting, as gdsfactory9's.

Args:
    src: Src.
    dest: Dest.

Returns:
    None.

```gdsf
import pathlib
from gdsfactory.install import copy

src = pathlib.Path("a.txt")
src.write_text("hello", encoding="utf-8")
dst = pathlib.Path("b.txt")
copy(src, dst)
dst.read_text(encoding="utf-8")
```

## `gdsfactory.install.make_link`

```python
def make_link(src: Path, dest: Path, overwrite: bool = True) -> None
```

*Source: [`python/gdsfactory/install.py:108`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/install.py#L108)*

Symlink `dest` to `src`, as gdsfactory9's.

Args:
    src: Src.
    dest: Dest.
    overwrite: Overwrite.

Returns:
    None.

```gdsf
import pathlib
from gdsfactory.install import make_link

src = pathlib.Path("target.txt")
src.write_text("ok", encoding="utf-8")
link = pathlib.Path("link.txt")
make_link(src, link)
link.is_symlink()
```

## `gdsfactory.install.remove_path_or_dir`

```python
def remove_path_or_dir(dest: Path) -> None
```

*Source: [`python/gdsfactory/install.py:144`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/install.py#L144)*

Remove a file, directory or symlink, as gdsfactory9's.

Args:
    dest: Dest.

Returns:
    None.

```gdsf
import pathlib
from gdsfactory.install import remove_path_or_dir

p = pathlib.Path("temp.txt")
p.write_text("bye", encoding="utf-8")
remove_path_or_dir(p)
p.exists()
```
