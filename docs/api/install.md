# install

*Generated from `@mirrors` docstrings by `scripts/gen_api_docs.py` (`just docs-gen`); do not edit by hand.*

3 mirrored callable(s) · 3 with runnable examples.

## `gdsfactory.install.copy`

```python
def copy(src: Path, dest: Path) -> None
```

*Source: [`python/gdsfactory/install.py:74`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/install.py#L74)*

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
src.write_text("hello")
dst = pathlib.Path("b.txt")
copy(src, dst)
dst.read_text()
```

## `gdsfactory.install.make_link`

```python
def make_link(src: Path, dest: Path, overwrite: bool = True) -> None
```

*Source: [`python/gdsfactory/install.py:106`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/install.py#L106)*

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
src.write_text("ok")
link = pathlib.Path("link.txt")
make_link(src, link)
link.is_symlink()
```

## `gdsfactory.install.remove_path_or_dir`

```python
def remove_path_or_dir(dest: Path) -> None
```

*Source: [`python/gdsfactory/install.py:142`](https://github.com/gdsfactory/gdsfactory/blob/main/python/gdsfactory/install.py#L142)*

Remove a file, directory or symlink, as gdsfactory9's.

Args:
    dest: Dest.

Returns:
    None.

```gdsf
import pathlib
from gdsfactory.install import remove_path_or_dir

p = pathlib.Path("temp.txt")
p.write_text("bye")
remove_path_or_dir(p)
p.exists()
```
