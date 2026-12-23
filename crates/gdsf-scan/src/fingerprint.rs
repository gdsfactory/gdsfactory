//! A factory's code fingerprint: its module plus the project modules that
//! module imports, transitively.
//!
//! One rule and one closure walk serve both the project scanner, over a
//! project's sources in memory, and the Python SDK, over the disk through a
//! [`ScanCache`].

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::analysis::{analyze, content_facts, named_imports, Analysis, ModuleFacts};

/// A project's Python modules: root-relative, `/`-separated path to content.
pub type Modules = BTreeMap<String, Vec<u8>>;

/// Reads every Python module the scan reads under `root` (see
/// [`crate::is_relevant`]). A file that cannot be read is left out.
#[must_use]
pub fn read_modules(root: &Path) -> Modules {
    let mut modules = Modules::new();
    // Symlinks are followed, as `import` follows them.
    for entry in walkdir::WalkDir::new(root)
        .follow_links(true)
        .into_iter()
        .filter_entry(|entry| crate::is_relevant(root, entry.path()))
        .flatten()
    {
        let path = entry.path();
        if !entry.file_type().is_file()
            || path.extension().and_then(|extension| extension.to_str()) != Some("py")
        {
            continue;
        }
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        let Some(relative) = relative
            .components()
            .map(|component| component.as_os_str().to_str())
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        if let Ok(bytes) = std::fs::read(path) {
            modules.insert(relative.join("/"), bytes);
        }
    }
    modules
}

/// The fingerprint of the module at `path` (root-relative, `/`-separated):
/// blake2b-64 over its import closure in path order, each entry its path, a
/// zero byte, its length as a little-endian `u64` and its bytes. `None` when
/// `path` is not one of `modules`.
#[must_use]
pub fn fingerprint(path: &str, modules: &Modules) -> Option<u64> {
    fingerprint_with(path, modules, true)
}

/// [`fingerprint`], told whether the root holds a `pyproject.toml`. The
/// resolution rule no longer depends on it (every base counts either way); it
/// is kept so callers state what they know.
#[must_use]
pub fn fingerprint_with(path: &str, modules: &Modules, pyproject: bool) -> Option<u64> {
    let mut source = InMemory::new(modules);
    let walked = walk(&mut source, path, pyproject)?;
    Some(hash_closure(
        walked
            .modules
            .iter()
            .map(|module| (module.as_str(), modules[module].as_slice())),
    ))
}

/// Every in-memory module's fingerprint, by path, for sources with no
/// filesystem (the web scan): the
/// browser's filesystem holds the sources only, so there is no
/// `pyproject.toml` and the root is the project directory the paths are
/// relative to, which the web realize imports from. `imports` holds the
/// modules' named imports when a scan has them already (a module missing from
/// it is parsed here).
#[must_use]
pub fn fingerprints_in_memory(
    modules: &Modules,
    imports: HashMap<String, Vec<String>>,
) -> BTreeMap<String, u64> {
    let mut source = InMemory { modules, imports };
    let mut out = BTreeMap::new();
    for path in modules.keys() {
        if let Some(walked) = walk(&mut source, path, false) {
            let print = hash_closure(
                walked
                    .modules
                    .iter()
                    .map(|module| (module.as_str(), modules[module].as_slice())),
            );
            out.insert(path.clone(), print);
        }
    }
    out
}

/// Every module's fingerprint, by path.
#[must_use]
pub fn fingerprints(modules: &Modules) -> BTreeMap<String, u64> {
    modules
        .keys()
        .filter_map(|path| Some((path.clone(), fingerprint(path, modules)?)))
        .collect()
}

/// The `pyproject.toml` directory a file's fingerprint resolves imports
/// against:
/// the nearest directory above it holding one. `None` when there is none, or
/// when the file sits in a hidden or ignored directory under it (the
/// project's own `.venv`): such a file is no project module and is rooted
/// where it is imported from, like an installed package.
#[must_use]
pub fn pyproject_root(file: &Path) -> Option<PathBuf> {
    let start = file.parent()?;
    for directory in start.ancestors() {
        if directory.join("pyproject.toml").exists() {
            return crate::in_project(directory, file).then(|| directory.to_owned());
        }
    }
    None
}

/// The root a file's fingerprint resolves imports against, and whether it
/// holds a `pyproject.toml`: [`pyproject_root`], else `scan_root`, the
/// directory the project is imported from (`gdsf realize` puts it on
/// `sys.path`). The Python SDK falls back the same way, to the directory its
/// module was imported from.
#[must_use]
pub fn fingerprint_root_of(file: &Path, scan_root: &Path) -> (PathBuf, bool) {
    match pyproject_root(file) {
        Some(root) => (root, true),
        None => (scan_root.to_owned(), false),
    }
}

/// blake2b-64 over modules in path order: each its path, a zero byte and the
/// [`digest`] of its bytes.
///
/// The per-file **digest** is hashed, not the file's bytes: a file is in every
/// closure that imports it, so hashing its bytes per closure re-hashes the
/// same content once per importer. Sampled, `Blake2bVarCore::compress` was 34%
/// of a fingerprint sweep and the bytes are already digested per file by
/// [`ScanCache`]. This changes the **value** — a revision is derived from it —
/// so stores are regenerated rather than migrated (amended).
fn hash_closure<'a>(modules: impl Iterator<Item = (&'a str, &'a [u8])>) -> u64 {
    hash_closure_digests(modules.map(|(path, content)| (path, digest(content))))
}

/// [`hash_closure`] over digests a caller already holds.
fn hash_closure_digests<'a>(modules: impl Iterator<Item = (&'a str, u64)>) -> u64 {
    use blake2::digest::consts::U8;
    use blake2::{Blake2b, Digest};

    let mut hasher = Blake2b::<U8>::new();
    for (path, digest) in modules {
        hasher.update(path.as_bytes());
        hasher.update([0u8]);
        hasher.update(digest.to_le_bytes());
    }
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&hasher.finalize());
    u64::from_le_bytes(bytes)
}

/// blake2b-64 of one file's bytes, read little-endian: the SDK's per-file
/// digest (`gdsfactory._digest`).
#[must_use]
pub fn digest(content: &[u8]) -> u64 {
    use blake2::digest::consts::U8;
    use blake2::{Blake2b, Digest};

    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&Blake2b::<U8>::digest(content));
    u64::from_le_bytes(bytes)
}

// ---------------------------------------------------------------------------
// The closure walk

/// A directory a resolution depends on: its stamp, and the **relevant** names
/// it held when the resolution was made.
///
/// The stamp alone is too coarse a vouch. Importing a module writes its
/// `__pycache__`, which moves the mtime of the directory that holds it without
/// changing which modules are there; a stamp-only check then reads every later
/// declaration as stale and re-walks its closure. Measured, that was half of
/// `import demo` (722 ms with bytecode written, 386 ms without). A name that
/// [`crate::is_relevant`] rejects cannot change a resolution, so it must not
/// move the vouch either.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vouch {
    dir: PathBuf,
    mtime_ns: i128,
    relevant: Arc<[OsString]>,
}

/// What a module's imports resolved to, and the directories that vouch for
/// it: each directory a candidate was probed in and found missing (or its
/// nearest existing ancestor), and each found module's directory. In memory
/// there are none.
#[derive(Debug, Clone, Default)]
struct Links {
    found: Vec<String>,
    absent_dirs: Vec<Vouch>,
    found_dirs: Vec<Vouch>,
}

impl Vouch {
    /// The map key: raw `OsString` bytes, so the hot path hashes and compares
    /// bytes rather than walking `Path` components.
    fn key(&self) -> OsString {
        self.dir.as_os_str().to_os_string()
    }
}

/// Whether a vouch still holds: the directory's stamp, or — when the stamp
/// moved — the same relevant names.
fn vouch_is_current(vouch: &Vouch) -> bool {
    // NTFS updates a directory's modification time lazily, so on Windows its
    // stamp alone can miss a module that appeared in the same tick it was
    // written; the relevant entries are the authority there. Elsewhere the
    // stamp is reliable and avoids the directory read while it holds.
    #[cfg(windows)]
    {
        relevant_names(&vouch.dir).as_slice() == &*vouch.relevant
    }
    #[cfg(not(windows))]
    {
        if dir_stamp(&vouch.dir) == Some(vouch.mtime_ns) {
            return true;
        }
        relevant_names(&vouch.dir).as_slice() == &*vouch.relevant
    }
}

/// Whether a single path component below a root is kept by
/// [`crate::is_relevant`].
fn is_relevant_component(name: &str) -> bool {
    !name.starts_with('.')
        && !matches!(
            name,
            "__pycache__" | "build" | "dist" | "node_modules" | "venv" | "target"
        )
}

/// Whether a `/`-separated root-relative path is kept by [`crate::is_relevant`],
/// without allocating a `PathBuf` or calling `strip_prefix`.
fn is_relevant_relative(relative: &str) -> bool {
    relative.is_empty() || relative.split('/').all(is_relevant_component)
}

/// Whether `root` is an installed-package container (`site-packages` or
/// `dist-packages`), where sibling top-level directories are independent
/// distributions rather than one project.
fn is_package_container(root: &Path) -> bool {
    matches!(
        root.file_name().and_then(OsStr::to_str),
        Some("site-packages" | "dist-packages")
    )
}

/// How far import resolution reaches from a root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackageScope<'a> {
    /// Normal project root: every relevant module under `root` may be followed.
    Project,
    /// Package container (`site-packages` / `dist-packages`) with a starting
    /// module `<top>/...`: only modules under `prefix` (`"<top>/"`) are
    /// followed, against base `""` only.
    Package { top: &'a str, prefix: &'a str },
    /// Package container with a top-level single-file module (`mod.py`): no
    /// sibling modules in the container are followed.
    SingleFile,
}

fn package_scope<'a>(root: &Path, relative: &'a str, pyproject: bool) -> PackageScope<'a> {
    if pyproject || !is_package_container(root) {
        return PackageScope::Project;
    }
    match relative.find('/') {
        Some(index) => PackageScope::Package {
            top: &relative[..index],
            prefix: &relative[..=index],
        },
        None => PackageScope::SingleFile,
    }
}

/// The names in `directory` that [`crate::is_relevant`] keeps, sorted: what a
/// vouch compares when the directory's stamp has moved.
fn relevant_names(directory: &Path) -> Vec<OsString> {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut names: Vec<OsString> = entries
        .flatten()
        .filter(|entry| {
            entry.file_name().to_str().map_or_else(
                || !entry.file_name().to_string_lossy().starts_with('.'),
                is_relevant_component,
            )
        })
        .map(|entry| entry.file_name())
        .collect();
    names.sort_unstable();
    names
}

/// Where a closure's modules come from.
trait Source {
    /// Whether `relative` is a readable module of this source.
    fn exists(&mut self, relative: &str) -> bool;
    /// The module's [`ModuleFacts`], for tracing a symbol to its module;
    /// `None` when it is no module of this source.
    fn module_facts(&mut self, relative: &str) -> Option<ModuleFacts>;
    /// What `relative`'s imports resolve to.
    fn links(&mut self, relative: &str, pyproject: bool) -> Arc<Links>;
    /// The cached closure of `relative` when it still describes the disk.
    fn cached_closure(&mut self, _relative: &str, _pyproject: bool) -> Option<Walked> {
        None
    }
}

/// The file a dotted module name resolves to, under any of `bases`.
fn module_file(source: &mut impl Source, dotted: &str, bases: &[String]) -> Option<String> {
    for base in bases {
        for candidate in candidates(base, dotted) {
            if source.module_facts(&candidate).is_some() {
                return Some(candidate);
            }
        }
    }
    None
}

/// The module `name` resolves to when it is read on `module`: the submodule
/// `module.name`, else the module that actually defines `name`, following
/// explicit and star re-exports.
fn resolve_symbol(
    source: &mut impl Source,
    module: &str,
    name: &str,
    bases: &[String],
    seen: &mut BTreeSet<(String, String)>,
) -> Option<String> {
    if !seen.insert((module.to_owned(), name.to_owned())) {
        return None;
    }
    if let Some(path) = module_file(source, &format!("{module}.{name}"), bases) {
        return Some(path);
    }
    let module_path = module_file(source, module, bases)?;
    let facts = source.module_facts(&module_path)?;
    if facts.defined.contains(name) {
        return Some(module_path);
    }
    // A chained read (`pkg.SYMBOL.attr`) names the module's symbol `SYMBOL`:
    // peel trailing attributes until one is defined there.
    let mut head = name;
    while let Some((prefix, _)) = head.split_once('.') {
        head = prefix;
        if facts.defined.contains(head) {
            return Some(module_path);
        }
    }
    for (source_module, imported) in &facts.re_exports {
        if imported == name {
            if let Some(path) = resolve_symbol(source, source_module, name, bases, seen) {
                return Some(path);
            }
        }
    }
    let stars = facts.star_exports.clone();
    for source_module in &stars {
        if let Some(path) = resolve_symbol(source, source_module, name, bases, seen) {
            return Some(path);
        }
    }
    None
}

/// A closure: its modules in path order, and the directories that vouch for
/// it (see [`Links`]): those probed in vain, and all of them.
struct Walked {
    modules: BTreeSet<String>,
    /// Keyed by raw `OsString` bytes, not `PathBuf`: raw byte comparison avoids
    /// walking path components.
    absent_dirs: BTreeMap<OsString, Vouch>,
    vouching: BTreeMap<OsString, Vouch>,
}

impl Walked {
    fn add_absent_dir(&mut self, vouch: &Vouch) {
        if !self.absent_dirs.contains_key(vouch.dir.as_os_str()) {
            let key = vouch.key();
            self.absent_dirs.insert(key.clone(), vouch.clone());
            self.vouching.insert(key, vouch.clone());
        }
    }

    fn add_vouching(&mut self, vouch: &Vouch) {
        if !self.vouching.contains_key(vouch.dir.as_os_str()) {
            self.vouching.insert(vouch.key(), vouch.clone());
        }
    }
}

/// The modules `start` imports by name, transitively, with itself.
fn walk(source: &mut impl Source, start: &str, pyproject: bool) -> Option<Walked> {
    if let Some(cached) = source.cached_closure(start, pyproject) {
        return Some(cached);
    }
    if !source.exists(start) {
        return None;
    }
    let mut walked = Walked {
        modules: BTreeSet::from([start.to_owned()]),
        absent_dirs: BTreeMap::new(),
        vouching: BTreeMap::new(),
    };
    let mut queue = vec![start.to_owned()];
    // Modules already expanded by a reused cached closure: they may still sit
    // in the queue from an earlier edge.
    let mut covered: HashSet<String> = HashSet::new();
    while let Some(current) = queue.pop() {
        if covered.contains(&current) {
            continue;
        }
        // A package `__init__` is a junction when it is reached as a
        // dependency: a symbol read resolves *through* it, but its
        // imports are not followed, so its re-export surface never enters the
        // closure. The module being fingerprinted is always expanded.
        if current != start && current.ends_with("__init__.py") {
            // A module the walk reached and could not read leaves no closure.
            if !source.exists(&current) {
                return None;
            }
            continue;
        }
        if let Some(cached) = source.cached_closure(&current, pyproject) {
            for module in &cached.modules {
                walked.modules.insert(module.clone());
                covered.insert(module.clone());
            }
            for vouch in cached.absent_dirs.values() {
                walked.add_absent_dir(vouch);
            }
            for vouch in cached.vouching.values() {
                walked.add_vouching(vouch);
            }
            continue;
        }
        // A module the walk reached and could not read leaves no closure.
        if !source.exists(&current) {
            return None;
        }
        let links = source.links(&current, pyproject);
        for vouch in &links.absent_dirs {
            walked.add_absent_dir(vouch);
        }
        for vouch in &links.found_dirs {
            walked.add_vouching(vouch);
        }
        for found in &links.found {
            if !walked.modules.contains(found.as_str()) {
                walked.modules.insert(found.clone());
                queue.push(found.clone());
            }
        }
    }
    Some(walked)
}

/// The bases a module's imports resolve against: the root, `src/`, and each
/// directory between the root and the importing file (a script's own
/// directory is on `sys.path`), with or without a `pyproject.toml`.
fn bases(importer: &str, _pyproject: bool) -> Vec<String> {
    let mut bases = vec![String::new(), "src/".to_owned()];
    let parts: Vec<&str> = importer.split('/').collect();
    for index in 1..parts.len() {
        let base = format!("{}/", parts[..index].join("/"));
        if !bases.contains(&base) {
            bases.push(base);
        }
    }
    bases
}

/// The candidate files a dotted module name may resolve to under `base`: the
/// package `a/b/__init__.py`, then `a/b.py` (a package wins, as in CPython).
fn candidates(base: &str, name: &str) -> [String; 2] {
    let mut package = String::with_capacity(base.len() + name.len() + 15);
    package.push_str(base);
    for character in name.chars() {
        package.push(if character == '.' { '/' } else { character });
    }
    let mut module = package.clone();
    package.push_str("/__init__.py");
    module.push_str(".py");
    [package, module]
}

/// The `(module, symbol)` splits of a recorded import or attribute-read name
/// `<module>.<symbol>`, **longest module first**:
/// `pkg.sub.mod.sym` resolves `pkg.sub.mod` directly instead of scanning every
/// ancestor `__init__.py` first, while `readpdk.DEFAULT.element_count` falls
/// through `readpdk.DEFAULT` (not a module) to `readpdk` + `DEFAULT.element_count`.
fn symbol_splits(name: &str) -> impl Iterator<Item = (&str, &str)> {
    name.rmatch_indices('.')
        .map(|(index, _)| (&name[..index], &name[index + 1..]))
}

/// Modules held in memory (a scan's, or the web's).
struct InMemory<'a> {
    modules: &'a Modules,
    imports: HashMap<String, Vec<String>>,
}

impl<'a> InMemory<'a> {
    fn new(modules: &'a Modules) -> Self {
        InMemory {
            modules,
            imports: HashMap::new(),
        }
    }

    fn imports_of(&mut self, relative: &str) -> Vec<String> {
        let Some(content) = self.modules.get(relative) else {
            return Vec::new();
        };
        self.imports
            .entry(relative.to_owned())
            .or_insert_with(|| named_imports(relative, content))
            .clone()
    }
}

impl Source for InMemory<'_> {
    fn exists(&mut self, relative: &str) -> bool {
        self.modules.contains_key(relative)
    }

    fn module_facts(&mut self, relative: &str) -> Option<ModuleFacts> {
        let content = self.modules.get(relative)?;
        Some(content_facts(relative, content))
    }

    /// Every base that has a candidate counts, since which comes first
    /// depends on `sys.path`.
    fn links(&mut self, relative: &str, pyproject: bool) -> Arc<Links> {
        let imports = self.imports_of(relative);
        let mut links = Links::default();
        let bases = bases(relative, pyproject);
        for name in &imports {
            if name.is_empty() {
                continue;
            }
            let mut resolved = false;
            for base in &bases {
                if let Some(found) = candidates(base, name).into_iter().find(|candidate| {
                    !candidate.ends_with("__init__.py") && self.modules.contains_key(candidate)
                }) {
                    links.found.push(found);
                    resolved = true;
                }
            }
            // `from a import c` where `c` is a name of `a`, not a submodule:
            // follow the module `a` itself, or the module
            // that actually defines `c`.
            if !resolved {
                let resolved_symbol = symbol_splits(name).find_map(|(parent, symbol)| {
                    resolve_symbol(self, parent, symbol, &bases, &mut BTreeSet::new())
                });
                if let Some(found) = resolved_symbol {
                    links.found.push(found);
                    continue;
                }
                if let Some((parent, _)) = name.rsplit_once('.') {
                    for base in &bases {
                        if let Some(found) =
                            candidates(base, parent).into_iter().find(|candidate| {
                                !candidate.ends_with("__init__.py")
                                    && self.modules.contains_key(candidate)
                            })
                        {
                            links.found.push(found);
                        }
                    }
                }
            }
        }
        Arc::new(links)
    }
}

// ---------------------------------------------------------------------------
// The disk, through a cache

/// One module of a [`DiskClosure`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosureFile {
    /// Root-relative, `/`-separated.
    pub path: String,
    /// [`digest`] of the bytes read.
    pub digest: u64,
    /// The file's modification time (ns since the epoch) and size when read.
    pub mtime_ns: i128,
    pub size: u64,
}

/// A module's fingerprint computed from the filesystem, reading only its
/// import closure, with what tells when it goes stale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiskClosure {
    pub fingerprint: u64,
    /// The closure, in path order.
    pub files: Vec<ClosureFile>,
    /// Each directory where an import probed for a module and found none (or
    /// its nearest existing ancestor), with its stamp and the relevant names
    /// it held: a module appearing there moves it.
    pub watched: Vec<Vouch>,
}

impl DiskClosure {
    /// Whether the closure still describes the disk under `root`: every file
    /// of it has its stamp, and every watched directory its time.
    #[must_use]
    pub fn is_current(&self, root: &Path) -> bool {
        self.files.iter().all(|file| {
            std::fs::metadata(full(root, &file.path)).is_ok_and(|metadata| {
                stamp(&metadata) == file.mtime_ns && metadata.len() == file.size
            })
        }) && self.watched.iter().all(vouch_is_current)
    }
}

/// A file's modification time, in ns since the epoch.
fn stamp(metadata: &std::fs::Metadata) -> i128 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        i128::from(metadata.mtime()) * 1_000_000_000 + i128::from(metadata.mtime_nsec())
    }
    #[cfg(not(unix))]
    {
        metadata
            .modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |duration| duration.as_nanos() as i128)
    }
}

#[cfg(not(windows))]
fn dir_stamp(directory: &Path) -> Option<i128> {
    std::fs::metadata(directory)
        .ok()
        .map(|metadata| stamp(&metadata))
}

/// `root` joined with a `/`-separated relative path, avoiding repeated
/// `PathBuf::push` reallocations on Unix.
fn full(root: &Path, relative: &str) -> PathBuf {
    if relative.is_empty() {
        return root.to_owned();
    }
    #[cfg(unix)]
    {
        let root_os = root.as_os_str();
        let mut buf = OsString::with_capacity(root_os.len() + 1 + relative.len());
        buf.push(root_os);
        if !root_os.as_encoded_bytes().ends_with(b"/") {
            buf.push("/");
        }
        buf.push(relative);
        PathBuf::from(buf)
    }
    #[cfg(not(unix))]
    {
        root.join(relative.split('/').collect::<PathBuf>())
    }
}

/// A module's transitive import closure as last computed for a root: its
/// modules with their stamps, and the directories that vouch for it. Reused
/// while every module keeps its stamp and every directory its relevant names,
/// so modules sharing a large import subgraph do not walk it again.
#[derive(Debug)]
struct CachedClosure {
    /// Root-relative module path, modification time (ns) and size.
    modules: Vec<(String, i128, u64)>,
    absent_dirs: BTreeMap<OsString, Vouch>,
    vouching: BTreeMap<OsString, Vouch>,
}

#[derive(Debug)]
struct ClosureScope {
    root: PathBuf,
    pyproject: bool,
    modules: HashMap<String, CachedClosure>,
}

/// Python files read from disk, by absolute path (`OsString` key so lookups
/// hash raw bytes rather than walking `Path` components), each kept while its
/// modification time and size stay the same: its bytes' [`digest`], its
/// indexed [`SymbolFacts`], its lazy [`Analysis`] and what its imports
/// resolved to. A long-lived process keeps one, so each file is read and
/// parsed once however many scans and closures it is in.
#[derive(Debug, Default)]
pub struct ScanCache {
    files: HashMap<OsString, CachedFile>,
    dirs: HashMap<OsString, CachedDir>,
    /// Symbol resolutions shared by files that import the same names. Each
    /// entry remembers the directories probed and the module facts read, so a
    /// moved directory or an edited module invalidates it.
    symbols: HashMap<SymbolKey, CachedSymbol>,
    /// The walk iteration the directory and file stamps were read in
    /// ([`disk_closure_cached`]). A directory or file is stamped once per
    /// iteration, not once per candidate probed in it; the next iteration
    /// stamps it again, so a directory that moved is seen and the walk
    /// converges.
    generation: u64,
    /// Candidate probes shared by modules that resolve the same names, each
    /// remembering the directories whose listings it read so a module
    /// appearing or going invalidates it.
    probes: HashMap<ProbeKey, CachedProbe>,
    /// Transitive closures by root and starting module, reused by walks that
    /// reach an unchanged dependency. Kept per scope (root, pyproject flag) so
    /// lookup needs no key allocation.
    closures: Vec<ClosureScope>,
    /// The open validation scope, if any.
    scope: Option<ValidationScope>,
}

/// One thread's open validation scope and its nesting depth.
#[derive(Debug)]
struct ValidationScope {
    owner: std::thread::ThreadId,
    depth: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ProbeKey {
    root: PathBuf,
    package: Option<(String, String)>,
    candidate: String,
}

#[derive(Debug)]
struct CachedProbe {
    result: Probe,
    dirs: Vec<Vouch>,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct SymbolKey {
    root: PathBuf,
    bases: Vec<String>,
    package: Option<(String, String)>,
    module: String,
    name: String,
}

#[derive(Debug)]
struct CachedSymbol {
    result: Option<String>,
    dirs: Vec<Vouch>,
    facts: Vec<(String, Option<Arc<SymbolFacts>>)>,
}

/// What one symbol resolution consults and records: visited modules, probed
/// directories and the module facts read, so the result can be cached and validated.
#[derive(Debug, Default)]
struct SymbolTrace {
    dirs: BTreeSet<OsString>,
    facts: Vec<(String, Option<Arc<SymbolFacts>>)>,
    seen: BTreeSet<(String, String)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntryKind {
    File,
    Dir,
    Other,
}

/// A directory's immediate entries, as last read.
#[derive(Debug)]
struct CachedDir {
    /// The iteration the stamp was read in.
    generation: u64,
    /// The directory's modification time (ns), `None` when the path is no
    /// directory (or unreadable): what [`existing_dir`] calls "not there".
    mtime_ns: Option<i128>,
    /// Its entries: name to kind (file / dir / other, following symlinks).
    entries: HashMap<OsString, EntryKind>,
    /// Its sorted relevant names, shared with every [`Vouch`] for this dir.
    relevant: Arc<[OsString]>,
}

/// Lightweight indexed facts a module needs for import closure and symbol
/// resolution (avoids cloning `ModuleFacts` or linearly scanning `re_exports`).
#[derive(Debug, Default)]
struct SymbolFacts {
    imports: Vec<String>,
    defined: HashSet<String>,
    /// `imported_name -> Vec<source_module>` in declaration order.
    re_exports: HashMap<String, Vec<String>>,
    star_exports: Vec<String>,
}

impl SymbolFacts {
    fn from_module_facts(mf: ModuleFacts) -> Self {
        let mut re_exports: HashMap<String, Vec<String>> = HashMap::new();
        for (source_module, imported) in mf.re_exports {
            re_exports.entry(imported).or_default().push(source_module);
        }
        Self {
            imports: mf.imports,
            defined: mf.defined.into_iter().collect(),
            re_exports,
            star_exports: mf.star_exports,
        }
    }

    fn from_analysis(analysis: &Analysis) -> Self {
        let mut re_exports: HashMap<String, Vec<String>> = HashMap::new();
        for (source_module, imported) in &analysis.re_exports {
            re_exports
                .entry(imported.clone())
                .or_default()
                .push(source_module.clone());
        }
        Self {
            imports: analysis.imports.clone(),
            defined: analysis.defined.iter().cloned().collect(),
            re_exports,
            star_exports: analysis.star_exports.clone(),
        }
    }
}

#[derive(Debug)]
struct CachedFile {
    /// The root the analysis was made against, and the file relative to it.
    root: PathBuf,
    relative: String,
    mtime_ns: i128,
    size: u64,
    digest: u64,
    /// The walk generation in which `(mtime_ns, size)` was last checked.
    checked_generation: u64,
    /// Lightweight symbol facts for fingerprinting (None for non-UTF-8 files).
    facts: Option<Arc<SymbolFacts>>,
    /// Full `Analysis`, populated lazily on [`ScanCache::analysis`].
    analysis: Option<Result<Analysis, String>>,
    links: Option<(bool, Arc<Links>)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Probe {
    /// The candidate is a file in this existing directory.
    Found(PathBuf),
    /// The candidate does not exist; this is its nearest existing ancestor dir.
    Absent(PathBuf),
}

/// Refreshes a directory listing for `generation` when its stamp moved,
/// reading the listing only then (and always on Windows, where NTFS updates a
/// directory's stamp lazily).
fn refresh_dir(cached: &mut CachedDir, directory: &Path, generation: u64) {
    if cached.generation == generation {
        return;
    }
    let mtime_ns = std::fs::metadata(directory)
        .ok()
        .filter(std::fs::Metadata::is_dir)
        .map(|metadata| stamp(&metadata));
    if cached.mtime_ns != mtime_ns || cfg!(windows) {
        if mtime_ns.is_some() {
            let (entries, relevant) = read_entries(directory);
            cached.entries = entries;
            cached.relevant = relevant;
        } else {
            cached.entries.clear();
            cached.relevant = Arc::from([]);
        }
    }
    cached.mtime_ns = mtime_ns;
    cached.generation = generation;
}

impl ScanCache {
    /// Keeps the walk generation fixed for [`Self::disk_closure_cached`] calls
    /// on this thread until [`Self::end_validation_scope`], so files and
    /// directories validated by one call are not stamped again by the next.
    /// Callers group work that takes the disk as one snapshot, such as a module
    /// import; a change made inside the scope is seen once it ends. A scope
    /// open on another thread does not batch this one.
    pub fn begin_validation_scope(&mut self) {
        let owner = std::thread::current().id();
        match &mut self.scope {
            Some(scope) if scope.owner == owner => scope.depth += 1,
            Some(_) => {}
            None => {
                self.next_generation();
                self.scope = Some(ValidationScope { owner, depth: 1 });
            }
        }
    }

    /// Closes a scope opened by [`Self::begin_validation_scope`] on this
    /// thread. The outermost close releases the generation so the next call
    /// validates the disk again.
    pub fn end_validation_scope(&mut self) {
        let owner = std::thread::current().id();
        if let Some(scope) = &mut self.scope {
            if scope.owner == owner {
                scope.depth = scope.depth.saturating_sub(1);
                if scope.depth == 0 {
                    self.scope = None;
                    self.next_generation();
                }
            }
        }
    }

    /// The generation whose file and directory stamps are valid for this
    /// thread's open validation scope, if one is open.
    pub fn validation_scope_generation(&self) -> Option<u64> {
        let owner = std::thread::current().id();
        self.scope
            .as_ref()
            .filter(|scope| scope.owner == owner)
            .map(|_| self.generation)
    }

    fn next_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1).max(1);
    }

    /// The cached closure of `relative` under `root` when every module in it
    /// keeps its stamp and every vouch directory its relevant names; `None`
    /// otherwise (the entry is dropped so an edited subgraph is walked again).
    fn cached_closure(&mut self, root: &Path, pyproject: bool, relative: &str) -> Option<Walked> {
        let index = self
            .closures
            .iter()
            .position(|scope| scope.pyproject == pyproject && scope.root == root)?;
        let mut entry = self.closures[index].modules.remove(relative)?;
        if !self.cached_closure_current(root, &mut entry) {
            return None;
        }
        let walked = Walked {
            modules: entry
                .modules
                .iter()
                .map(|(module, _, _)| module.clone())
                .collect(),
            absent_dirs: entry.absent_dirs.clone(),
            vouching: entry.vouching.clone(),
        };
        self.closures[index]
            .modules
            .insert(relative.to_owned(), entry);
        Some(walked)
    }

    fn cached_closure_current(&mut self, root: &Path, entry: &mut CachedClosure) -> bool {
        for (relative, mtime_ns, size) in &entry.modules {
            let path = full(root, relative);
            let Ok(file) = self.file_for_fingerprint(root, &path) else {
                return false;
            };
            if file.mtime_ns != *mtime_ns || file.size != *size {
                return false;
            }
        }
        for vouch in entry.vouching.values_mut() {
            let (current, updated) = self.check_vouch_in_gen(vouch);
            if !current {
                return false;
            }
            if let Some(mtime_ns) = updated {
                vouch.mtime_ns = mtime_ns;
            }
        }
        for vouch in entry.absent_dirs.values_mut() {
            let key = vouch.key();
            if let Some(fresh) = entry.vouching.get(&key) {
                vouch.mtime_ns = fresh.mtime_ns;
            }
        }
        true
    }

    fn remember_closure(
        &mut self,
        root: &Path,
        pyproject: bool,
        relative: &str,
        closure: CachedClosure,
    ) {
        let scope = match self
            .closures
            .iter()
            .position(|scope| scope.pyproject == pyproject && scope.root == root)
        {
            Some(index) => &mut self.closures[index],
            None => {
                self.closures.push(ClosureScope {
                    root: root.to_owned(),
                    pyproject,
                    modules: HashMap::new(),
                });
                self.closures.last_mut().expect("just pushed")
            }
        };
        scope.modules.insert(relative.to_owned(), closure);
    }

    /// The directory at `directory`, listed once per walk iteration: its
    /// stamp is read again each iteration, and the listing is re-read only
    /// when the stamp moved. Probing a candidate is then a lookup, where it
    /// used to be a `stat` per candidate per base per import.
    fn dir(&mut self, directory: &Path) -> &CachedDir {
        let generation = self.generation;
        let key = directory.as_os_str();
        if !self.dirs.contains_key(key) {
            self.dirs.insert(
                key.to_os_string(),
                CachedDir {
                    generation: u64::MAX,
                    mtime_ns: None,
                    entries: HashMap::new(),
                    relevant: Arc::from([]),
                },
            );
        }
        let cached = self.dirs.get_mut(key).expect("inserted above");
        refresh_dir(cached, directory, generation);
        cached
    }

    /// Whether a cached [`Vouch`] still holds in the current walk generation,
    /// using [`Self::dir`] so each directory is statted at most once per walk.
    /// Returns `(is_current, refreshed_mtime_ns)` when the mtime moved without
    /// changing relevant entries (e.g. `__pycache__` was created).
    fn check_vouch_in_gen(&mut self, vouch: &Vouch) -> (bool, Option<i128>) {
        let cached = self.dir(&vouch.dir);
        let Some(mtime_ns) = cached.mtime_ns else {
            return (false, None);
        };
        #[cfg(windows)]
        {
            if cached.relevant == vouch.relevant {
                let updated = (mtime_ns != vouch.mtime_ns).then_some(mtime_ns);
                (true, updated)
            } else {
                (false, None)
            }
        }
        #[cfg(not(windows))]
        {
            if mtime_ns == vouch.mtime_ns {
                return (true, None);
            }
            if cached.relevant == vouch.relevant {
                (true, Some(mtime_ns))
            } else {
                (false, None)
            }
        }
    }

    /// The nearest existing directory holding `path` (itself when it is one).
    fn existing_dir(&mut self, path: &Path) -> PathBuf {
        let mut directory = path.to_owned();
        loop {
            if self.dir(&directory).mtime_ns.is_some() {
                return directory;
            }
            let Some(parent) = directory.parent().map(Path::to_owned) else {
                return directory;
            };
            if parent == directory {
                return directory;
            }
            directory = parent;
        }
    }

    /// Top-down candidate probe under `start_dir`: walks existing directory
    /// listings from `start_dir` down through `relative`, so a missing prefix
    /// stops immediately at its nearest existing ancestor with zero `ENOENT`
    /// `stat` syscalls. Records each directory whose listing was read in
    /// `traced`.
    fn probe_from(
        &mut self,
        mut cur_dir: PathBuf,
        relative: &str,
        traced: &mut Vec<PathBuf>,
    ) -> Probe {
        let (dir_part, file_name) = match relative.rsplit_once('/') {
            Some((dirs, file)) => (Some(dirs), file),
            None => (None, relative),
        };
        let mut first = true;
        if let Some(dirs) = dir_part {
            for comp in dirs.split('/') {
                let (exists, kind) = {
                    let cached = self.dir(&cur_dir);
                    (
                        cached.mtime_ns.is_some(),
                        cached.entries.get(OsStr::new(comp)).copied(),
                    )
                };
                if !exists {
                    if first {
                        let existing = self.existing_dir(&cur_dir);
                        traced.push(existing.clone());
                        return Probe::Absent(existing);
                    }
                    cur_dir.pop();
                    return Probe::Absent(cur_dir);
                }
                traced.push(cur_dir.clone());
                first = false;
                if kind != Some(EntryKind::Dir) {
                    return Probe::Absent(cur_dir);
                }
                cur_dir.push(comp);
            }
        }
        let (exists, kind) = {
            let cached = self.dir(&cur_dir);
            (
                cached.mtime_ns.is_some(),
                cached.entries.get(OsStr::new(file_name)).copied(),
            )
        };
        if !exists {
            if first {
                let existing = self.existing_dir(&cur_dir);
                traced.push(existing.clone());
                return Probe::Absent(existing);
            }
            cur_dir.pop();
            return Probe::Absent(cur_dir);
        }
        traced.push(cur_dir.clone());
        if kind == Some(EntryKind::File) {
            Probe::Found(cur_dir)
        } else {
            Probe::Absent(cur_dir)
        }
    }

    /// Probes `candidate` (root-relative, `/`-separated) under `root`,
    /// enforcing relevance and [`PackageScope`]. Returns `None` when the
    /// candidate is irrelevant or outside the package scope (so it is neither
    /// probed nor vouched).
    fn probe_candidate(
        &mut self,
        root: &Path,
        candidate: &str,
        scope: PackageScope<'_>,
    ) -> Option<Probe> {
        if !is_relevant_relative(candidate) {
            return None;
        }
        let (package, start, relative) = match scope {
            PackageScope::SingleFile => return None,
            PackageScope::Project => (None, root.to_owned(), candidate),
            PackageScope::Package { top, prefix } => {
                let sub = candidate.strip_prefix(prefix)?;
                (
                    Some((top.to_owned(), prefix.to_owned())),
                    full(root, top),
                    sub,
                )
            }
        };
        let key = ProbeKey {
            root: root.to_owned(),
            package,
            candidate: candidate.to_owned(),
        };
        if let Some(mut entry) = self.probes.remove(&key) {
            let mut all_current = true;
            let mut any_updated = false;
            for vouch in &entry.dirs {
                let (current, updated) = self.check_vouch_in_gen(vouch);
                if !current {
                    all_current = false;
                    break;
                }
                if updated.is_some() {
                    any_updated = true;
                }
            }
            if all_current {
                if any_updated {
                    for vouch in &mut entry.dirs {
                        if let Some(mtime_ns) = self.dir(&vouch.dir).mtime_ns {
                            vouch.mtime_ns = mtime_ns;
                        }
                    }
                }
                let result = entry.result.clone();
                self.probes.insert(key, entry);
                return Some(result);
            }
        }
        let mut traced = Vec::new();
        let result = self.probe_from(start, relative, &mut traced);
        let mut dirs = Vec::with_capacity(traced.len());
        for dir in traced {
            let cached = self.dir(&dir);
            if let Some(mtime_ns) = cached.mtime_ns {
                dirs.push(Vouch {
                    dir,
                    mtime_ns,
                    relevant: Arc::clone(&cached.relevant),
                });
            }
        }
        if !dirs.is_empty() {
            self.probes.insert(
                key,
                CachedProbe {
                    result: result.clone(),
                    dirs,
                },
            );
        }
        Some(result)
    }

    /// Resolves a module's `imports` against the filesystem, through the
    /// directory cache: a candidate counts when it is a file
    /// [`crate::is_relevant`] keeps (and within the package's scope for a
    /// package container).
    fn resolve(
        &mut self,
        root: &Path,
        relative: &str,
        imports: &[String],
        pyproject: bool,
    ) -> Links {
        let scope = package_scope(root, relative, pyproject);
        if matches!(scope, PackageScope::SingleFile) {
            return Links::default();
        }
        let mut found = Vec::new();
        let mut absent_dirs: BTreeSet<OsString> = BTreeSet::new();
        let mut found_dirs: BTreeSet<OsString> = BTreeSet::new();
        let bases = match scope {
            PackageScope::Project => bases(relative, pyproject),
            PackageScope::Package { .. } => vec![String::new()],
            PackageScope::SingleFile => unreachable!(),
        };
        for name in imports {
            if name.is_empty() {
                continue;
            }
            // In a package container, quickly skip imports that cannot belong
            // to this top-level package before allocating candidate paths.
            if let PackageScope::Package { top, .. } = scope {
                let first = name.split('.').next().unwrap_or(name);
                if first != top {
                    continue;
                }
            }
            let mut resolved = false;
            for base in &bases {
                for candidate in candidates(base, name) {
                    let Some(probe) = self.probe_candidate(root, &candidate, scope) else {
                        continue;
                    };
                    match probe {
                        Probe::Found(dir) => {
                            found_dirs.insert(dir.into_os_string());
                            // A package `__init__` is a junction, not a dependency: leave it for the symbol resolver to name
                            // when a read actually uses it, matching the in-memory
                            // closure; a routing import never puts it in on its own.
                            if !candidate.ends_with("__init__.py") {
                                found.push(candidate);
                                resolved = true;
                                break;
                            }
                        }
                        Probe::Absent(dir) => {
                            absent_dirs.insert(dir.into_os_string());
                        }
                    }
                }
            }
            // `from a import c` where `c` is a name of `a`, not a submodule:
            // follow the module that actually defines `c`,
            // else fall back to the module `a` itself.
            if !resolved {
                let resolved_symbol = symbol_splits(name).find_map(|(parent, symbol)| {
                    self.resolve_symbol_cached(root, parent, symbol, &bases, scope)
                });
                if let Some(found_path) = resolved_symbol {
                    if let Some(parent_dir) = full(root, &found_path).parent() {
                        found_dirs.insert(parent_dir.as_os_str().to_os_string());
                    }
                    found.push(found_path);
                    resolved = true;
                }
            }
            if !resolved {
                if let Some((parent, _)) = name.rsplit_once('.') {
                    for base in &bases {
                        for candidate in candidates(base, parent) {
                            let Some(probe) = self.probe_candidate(root, &candidate, scope) else {
                                continue;
                            };
                            match probe {
                                Probe::Found(dir) => {
                                    found_dirs.insert(dir.into_os_string());
                                    if !candidate.ends_with("__init__.py") {
                                        found.push(candidate);
                                    }
                                    break;
                                }
                                Probe::Absent(dir) => {
                                    absent_dirs.insert(dir.into_os_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut stamp_dirs = |directories: BTreeSet<OsString>| -> Vec<Vouch> {
            let mut stamped = Vec::with_capacity(directories.len());
            for dir_os in directories {
                let directory = PathBuf::from(dir_os);
                let cached = self.dir(&directory);
                let Some(mtime_ns) = cached.mtime_ns else {
                    continue;
                };
                stamped.push(Vouch {
                    dir: directory,
                    mtime_ns,
                    relevant: Arc::clone(&cached.relevant),
                });
            }
            stamped
        };
        let (absent_dirs, found_dirs) = (stamp_dirs(absent_dirs), stamp_dirs(found_dirs));
        Links {
            found,
            absent_dirs,
            found_dirs,
        }
    }

    /// The file at `path` (absolute, under `root`) for fingerprinting: skips
    /// `stat` when already checked in the current walk generation, and parses
    /// only lightweight [`SymbolFacts`] (leaving full [`Analysis`] lazy).
    fn file_for_fingerprint(&mut self, root: &Path, path: &Path) -> std::io::Result<&CachedFile> {
        let key = path.as_os_str();
        let generation = self.generation;
        if let Some(cached) = self.files.get(key) {
            if cached.checked_generation == generation && cached.root == root {
                return Ok(&self.files[key]);
            }
        }
        let metadata = std::fs::metadata(path)?;
        let (mtime_ns, size) = (stamp(&metadata), metadata.len());
        let fresh = self.files.get(key).is_some_and(|cached| {
            cached.mtime_ns == mtime_ns && cached.size == size && cached.root == root
        });
        if fresh {
            let cached = self.files.get_mut(key).expect("checked fresh");
            cached.checked_generation = generation;
            return Ok(&self.files[key]);
        }
        let content = std::fs::read(path)?;
        let relative = path
            .strip_prefix(root)
            .unwrap_or(path)
            .components()
            .map(|component| component.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        let facts = std::str::from_utf8(&content).ok().map(|_| {
            Arc::new(SymbolFacts::from_module_facts(content_facts(
                &relative, &content,
            )))
        });
        let file = CachedFile {
            root: root.to_owned(),
            relative,
            mtime_ns,
            size,
            digest: digest(&content),
            checked_generation: generation,
            facts,
            analysis: None,
            links: None,
        };
        self.files.insert(key.to_os_string(), file);
        Ok(&self.files[key])
    }

    /// One file's full [`Analysis`] against `root`: read and parsed unless the
    /// cache holds it with an unchanged stamp. A file that cannot be read, or
    /// is not UTF-8, is the error a scan reports.
    ///
    /// # Errors
    ///
    /// The read error, or invalid UTF-8.
    pub fn analysis(&mut self, root: &Path, path: &Path) -> std::io::Result<&Analysis> {
        let key = path.as_os_str();
        let metadata = std::fs::metadata(path)?;
        let (mtime_ns, size) = (stamp(&metadata), metadata.len());
        let has_fresh_analysis = self.files.get(key).is_some_and(|cached| {
            cached.mtime_ns == mtime_ns
                && cached.size == size
                && cached.root == root
                && cached.analysis.is_some()
        });
        if !has_fresh_analysis {
            let content = std::fs::read(path)?;
            let relative = path
                .strip_prefix(root)
                .unwrap_or(path)
                .components()
                .map(|component| component.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            let (analysis, facts) = match std::str::from_utf8(&content) {
                Ok(source) => {
                    let analysis = analyze(root, path, source);
                    let facts = Arc::new(SymbolFacts::from_analysis(&analysis));
                    (Ok(analysis), Some(facts))
                }
                Err(_) => (Err("stream did not contain valid UTF-8".to_owned()), None),
            };
            let existing_links = self.files.get(key).and_then(|cached| {
                (cached.mtime_ns == mtime_ns && cached.size == size && cached.root == root)
                    .then(|| cached.links.clone())
                    .flatten()
            });
            let file = CachedFile {
                root: root.to_owned(),
                relative,
                mtime_ns,
                size,
                digest: digest(&content),
                // Direct `analysis()` calls happen outside a walk generation,
                // so the next `disk_closure_cached` still checks metadata.
                checked_generation: 0,
                facts,
                analysis: Some(analysis),
                links: existing_links,
            };
            self.files.insert(key.to_os_string(), file);
        }
        match self.files[key].analysis.as_ref().expect("populated above") {
            Ok(analysis) => Ok(analysis),
            Err(message) => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                message.clone(),
            )),
        }
    }

    /// The file's resolved imports, from the cache while the directories that
    /// vouch for them keep their times (or relevant names).
    fn links(&mut self, path: &Path, pyproject: bool) -> Arc<Links> {
        let key = path.as_os_str();
        let cached_links = self.files.get(key).and_then(|file| {
            let (cached_pyproject, links) = file.links.as_ref()?;
            (*cached_pyproject == pyproject).then(|| Arc::clone(links))
        });
        if let Some(links) = cached_links {
            let mut all_current = true;
            let mut any_mtime_updated = false;
            for vouch in links.absent_dirs.iter().chain(&links.found_dirs) {
                let (current, updated) = self.check_vouch_in_gen(vouch);
                if !current {
                    all_current = false;
                    break;
                }
                if updated.is_some() {
                    any_mtime_updated = true;
                }
            }
            if all_current {
                if !any_mtime_updated {
                    return links;
                }
                // Refresh mtime on vouches whose stamp moved without changing
                // relevant entries (e.g. `__pycache__` appeared) so later
                // checks stay on the fast stat-only path.
                let mut refreshed = (*links).clone();
                for vouch in refreshed
                    .absent_dirs
                    .iter_mut()
                    .chain(&mut refreshed.found_dirs)
                {
                    if let Some(mtime_ns) = self.dir(&vouch.dir).mtime_ns {
                        vouch.mtime_ns = mtime_ns;
                    }
                }
                let refreshed = Arc::new(refreshed);
                if let Some(file) = self.files.get_mut(key) {
                    file.links = Some((pyproject, Arc::clone(&refreshed)));
                }
                return refreshed;
            }
        }
        let Some(file) = self.files.get(key) else {
            return Arc::new(Links::default());
        };
        let facts = file.facts.clone();
        let (root, relative) = (file.root.clone(), file.relative.clone());
        let links = match facts {
            Some(facts) => Arc::new(self.resolve(&root, &relative, &facts.imports, pyproject)),
            None => Arc::new(Links::default()),
        };
        if let Some(file) = self.files.get_mut(key) {
            file.links = Some((pyproject, Arc::clone(&links)));
        }
        links
    }

    /// One module's indexed [`SymbolFacts`], for tracing a symbol to its module
    /// without cloning.
    fn symbol_facts(&mut self, root: &Path, relative: &str) -> Option<Arc<SymbolFacts>> {
        if !is_relevant_relative(relative) {
            return None;
        }
        let path = full(root, relative);
        let file = self.file_for_fingerprint(root, &path).ok()?;
        file.facts.clone()
    }

    /// One module's [`SymbolFacts`], also recording the files it consulted
    /// in `trace` so a cached symbol resolution can be validated.
    fn symbol_facts_traced(
        &mut self,
        root: &Path,
        relative: &str,
        trace: &mut SymbolTrace,
    ) -> Option<Arc<SymbolFacts>> {
        let facts = self.symbol_facts(root, relative);
        trace.facts.push((relative.to_owned(), facts.clone()));
        facts
    }

    /// A symbol resolution from the cache while the directories it probed and
    /// the module facts it read are current, else computed and cached.
    fn resolve_symbol_cached(
        &mut self,
        root: &Path,
        module: &str,
        name: &str,
        bases: &[String],
        scope: PackageScope<'_>,
    ) -> Option<String> {
        let package = match scope {
            PackageScope::Project => None,
            PackageScope::Package { top, prefix } => Some((top.to_owned(), prefix.to_owned())),
            PackageScope::SingleFile => return None,
        };
        let key = SymbolKey {
            root: root.to_owned(),
            bases: bases.to_vec(),
            package,
            module: module.to_owned(),
            name: name.to_owned(),
        };
        // Take the entry out so validation can read through `self`; a hit puts it back.
        if let Some(entry) = self.symbols.remove(&key) {
            if self.cached_symbol_current(root, &entry) {
                let result = entry.result.clone();
                self.symbols.insert(key, entry);
                return result;
            }
        }
        let mut trace = SymbolTrace::default();
        let result = self.resolve_symbol(root, module, name, bases, scope, &mut trace);
        let mut dirs = Vec::with_capacity(trace.dirs.len());
        for dir_os in trace.dirs {
            let directory = PathBuf::from(dir_os);
            let cached = self.dir(&directory);
            let Some(mtime_ns) = cached.mtime_ns else {
                continue;
            };
            dirs.push(Vouch {
                dir: directory,
                mtime_ns,
                relevant: Arc::clone(&cached.relevant),
            });
        }
        self.symbols.insert(
            key,
            CachedSymbol {
                result: result.clone(),
                dirs,
                facts: trace.facts,
            },
        );
        result
    }

    /// Whether a cached symbol resolution still describes the disk: every
    /// directory it probed holds the same relevant names, and every module
    /// fact it read is the same cached parse.
    fn cached_symbol_current(&mut self, root: &Path, entry: &CachedSymbol) -> bool {
        for vouch in &entry.dirs {
            let (current, _) = self.check_vouch_in_gen(vouch);
            if !current {
                return false;
            }
        }
        for (relative, cached) in &entry.facts {
            let now = self.symbol_facts(root, relative);
            match (cached, now) {
                (Some(cached), Some(now)) if Arc::ptr_eq(cached, &now) => {}
                (None, None) => {}
                _ => return false,
            }
        }
        true
    }

    /// The file a dotted module name resolves to, under any of `bases`.
    fn module_path(
        &mut self,
        root: &Path,
        dotted: &str,
        bases: &[String],
        scope: PackageScope<'_>,
        trace: &mut SymbolTrace,
    ) -> Option<String> {
        if let PackageScope::Package { top, .. } = scope {
            let first = dotted.split('.').next().unwrap_or(dotted);
            if first != top {
                return None;
            }
        }
        for base in bases {
            for candidate in candidates(base, dotted) {
                match self.probe_candidate(root, &candidate, scope) {
                    Some(Probe::Found(dir)) => {
                        trace.dirs.insert(dir.into_os_string());
                        return Some(candidate);
                    }
                    Some(Probe::Absent(dir)) => {
                        trace.dirs.insert(dir.into_os_string());
                    }
                    None => {}
                }
            }
        }
        None
    }

    /// The module `name` resolves to when it is read on `module`.
    fn resolve_symbol(
        &mut self,
        root: &Path,
        module: &str,
        name: &str,
        bases: &[String],
        scope: PackageScope<'_>,
        trace: &mut SymbolTrace,
    ) -> Option<String> {
        if let PackageScope::Package { top, .. } = scope {
            let first = module.split('.').next().unwrap_or(module);
            if first != top {
                return None;
            }
        }
        if !trace.seen.insert((module.to_owned(), name.to_owned())) {
            return None;
        }
        if let Some(path) = self.module_path(root, &format!("{module}.{name}"), bases, scope, trace)
        {
            return Some(path);
        }
        let module_path = self.module_path(root, module, bases, scope, trace)?;
        let facts = self.symbol_facts_traced(root, &module_path, trace)?;
        if facts.defined.contains(name) {
            return Some(module_path);
        }
        // A chained read (`pkg.SYMBOL.attr`) names the module's symbol
        // `SYMBOL`: peel trailing attributes until one is defined there.
        let mut head = name;
        while let Some((prefix, _)) = head.split_once('.') {
            head = prefix;
            if facts.defined.contains(head) {
                return Some(module_path);
            }
        }
        if let Some(sources) = facts.re_exports.get(name) {
            for source_module in sources {
                if let Some(path) =
                    self.resolve_symbol(root, source_module, name, bases, scope, trace)
                {
                    return Some(path);
                }
            }
        }
        for source_module in &facts.star_exports {
            if let Some(path) = self.resolve_symbol(root, source_module, name, bases, scope, trace)
            {
                return Some(path);
            }
        }
        None
    }
}

/// A directory's immediate entries (name to kind, following symlinks) and its
/// sorted relevant names. An unreadable directory has none.
fn read_entries(directory: &Path) -> (HashMap<OsString, EntryKind>, Arc<[OsString]>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return (HashMap::new(), Arc::from([]));
    };
    let mut map = HashMap::new();
    let mut relevant = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let kind = match entry.file_type() {
            Ok(ft) if ft.is_file() => EntryKind::File,
            Ok(ft) if ft.is_dir() => EntryKind::Dir,
            Ok(ft) if ft.is_symlink() => {
                let target = entry.path();
                if target.is_file() {
                    EntryKind::File
                } else if target.is_dir() {
                    EntryKind::Dir
                } else {
                    EntryKind::Other
                }
            }
            _ => EntryKind::Other,
        };
        let keep = name.to_str().map_or_else(
            || !name.to_string_lossy().starts_with('.'),
            is_relevant_component,
        );
        if keep {
            relevant.push(name.clone());
        }
        map.insert(name, kind);
    }
    relevant.sort_unstable();
    (map, Arc::from(relevant))
}

/// The disk under `root`, read through a [`ScanCache`].
struct OnDisk<'a> {
    cache: &'a mut ScanCache,
    root: &'a Path,
}

impl Source for OnDisk<'_> {
    fn exists(&mut self, relative: &str) -> bool {
        if !is_relevant_relative(relative) {
            return false;
        }
        let path = full(self.root, relative);
        self.cache.file_for_fingerprint(self.root, &path).is_ok()
    }

    fn module_facts(&mut self, _relative: &str) -> Option<ModuleFacts> {
        // `OnDisk::links` resolves symbols directly through `ScanCache::resolve_symbol`.
        None
    }

    fn links(&mut self, relative: &str, pyproject: bool) -> Arc<Links> {
        self.cache.links(&full(self.root, relative), pyproject)
    }

    fn cached_closure(&mut self, relative: &str, pyproject: bool) -> Option<Walked> {
        self.cache.cached_closure(self.root, pyproject, relative)
    }
}

/// [`fingerprint_with`] for the module at `start` (root-relative,
/// `/`-separated) under `root`, reading the filesystem instead of a scan:
/// only the modules of its closure are read. The same rule as
/// [`fingerprint_with`] over [`read_modules`]: a candidate counts when it is
/// a file [`crate::is_relevant`] keeps. `None` when `start` is not such a
/// file.
#[must_use]
pub fn disk_closure(root: &Path, start: &str, pyproject: bool) -> Option<DiskClosure> {
    disk_closure_cached(&mut ScanCache::default(), root, start, pyproject)
}

/// [`disk_closure`], reading through `cache`. A closure whose directories
/// moved while it was read (a module appeared or went) is read again. Inside a
/// validation scope ([`ScanCache::begin_validation_scope`]) the first call
/// stamps the disk and later calls reuse those stamps.
#[must_use]
pub fn disk_closure_cached(
    cache: &mut ScanCache,
    root: &Path,
    start: &str,
    pyproject: bool,
) -> Option<DiskClosure> {
    if cache.validation_scope_generation().is_none() {
        cache.next_generation();
    }
    loop {
        // One generation per attempt (starting at 1; 0 is reserved for
        // `analysis()` outside a walk): the directory and file stamps are read
        // once each, and the next attempt reads them again, so a directory
        // that moved while we walked is seen and the walk converges. The first
        // attempt in a validation scope keeps the scope's generation.
        let walked = walk(&mut OnDisk { cache, root }, start, pyproject)?;
        if !walked.vouching.values().all(vouch_is_current) {
            cache.next_generation();
            continue;
        }
        // Every module the walk kept was read into the cache.
        let files: Vec<&CachedFile> = walked
            .modules
            .iter()
            .map(|relative| &cache.files[full(root, relative).as_os_str()])
            .collect();
        let fingerprint = hash_closure_digests(
            walked
                .modules
                .iter()
                .zip(&files)
                .map(|(relative, file)| (relative.as_str(), file.digest)),
        );
        let mut closure_files = Vec::with_capacity(files.len());
        let mut module_stamps = Vec::with_capacity(files.len());
        for (relative, file) in walked.modules.iter().zip(&files) {
            closure_files.push(ClosureFile {
                path: relative.clone(),
                digest: file.digest,
                mtime_ns: file.mtime_ns,
                size: file.size,
            });
            module_stamps.push((relative.clone(), file.mtime_ns, file.size));
        }
        drop(files);
        cache.remember_closure(
            root,
            pyproject,
            start,
            CachedClosure {
                modules: module_stamps,
                absent_dirs: walked.absent_dirs.clone(),
                vouching: walked.vouching.clone(),
            },
        );
        return Some(DiskClosure {
            fingerprint,
            files: closure_files,
            watched: walked.absent_dirs.into_values().collect(),
        });
    }
}

/// The modules `path` imports by name, transitively, with itself; ordered by
/// path.
#[cfg(test)]
fn closure(path: &str, modules: &Modules, pyproject: bool) -> Option<BTreeSet<String>> {
    walk(&mut InMemory::new(modules), path, pyproject).map(|walked| walked.modules)
}

#[cfg(test)]
mod tests {
    use quickcheck_macros::quickcheck;

    use super::*;

    fn modules(files: &[(&str, &str)]) -> Modules {
        files
            .iter()
            .map(|(path, source)| ((*path).to_owned(), source.as_bytes().to_vec()))
            .collect()
    }

    #[test]
    fn the_closure_follows_named_imports_only() {
        let files = modules(&[
            ("pkg/__init__.py", "from . import a, b\nUSES = (a, b)\n"),
            ("pkg/a.py", "from .helpers import width\nUSES = width\n"),
            ("pkg/b.py", "import pkg.c\nUSES = pkg.c\n"),
            ("pkg/c.py", ""),
            (
                "pkg/helpers.py",
                "def width():\n    import os\n    return 1\n",
            ),
        ]);
        let closure = closure("pkg/a.py", &files, true).unwrap();
        assert_eq!(
            closure.into_iter().collect::<Vec<_>>(),
            vec!["pkg/a.py".to_owned(), "pkg/helpers.py".to_owned()],
            "the executed-but-unnamed package `__init__` is not followed"
        );
        let closure = closure_names("pkg/__init__.py", &files);
        assert_eq!(
            closure,
            vec![
                "pkg/__init__.py",
                "pkg/a.py",
                "pkg/b.py",
                "pkg/c.py",
                "pkg/helpers.py"
            ]
        );
    }

    #[test]
    fn an_attribute_read_names_its_symbol_only() {
        // `import pkg as _impl; _impl.bend_euler` follows `bend_euler`'s
        // defining module through the explicit re-export, and nothing else in
        // `pkg`.
        let files = modules(&[
            (
                "pkg/__init__.py",
                "from .bends import bend_euler\nfrom .other import other\n",
            ),
            (
                "pkg/bends/__init__.py",
                "from .bend_euler import bend_euler\n",
            ),
            (
                "pkg/bends/bend_euler.py",
                "def bend_euler():\n    return 1\n",
            ),
            ("pkg/other.py", "def other():\n    return 1\n"),
            ("app.py", "import pkg as _impl\nUSES = _impl.bend_euler\n"),
        ]);
        assert_eq!(
            closure_names("app.py", &files),
            vec!["app.py", "pkg/bends/bend_euler.py"],
            "the umbrella and the unrelated symbol are not followed"
        );
    }

    #[test]
    fn imported_module_handles_follow_used_symbols_in_both_import_forms() {
        for import in [
            "import pkg.routing as routing",
            "from pkg import routing",
            "from pkg import routing as rt",
            "from . import routing",
            "from . import routing as rt",
            "from ..pkg import routing as rt",
        ] {
            let handle = if import.ends_with(" as rt") {
                "rt"
            } else {
                "routing"
            };
            let source = format!("def cell():\n    {import}\n    return {handle}.route_bundle()\n");
            let mut files = modules(&[
                ("pkg/__init__.py", ""),
                (
                    "pkg/routing/__init__.py",
                    "from .bundle import route_bundle\nfrom .other import other\n",
                ),
                (
                    "pkg/routing/bundle.py",
                    "def route_bundle():\n    return 1\n",
                ),
                ("pkg/routing/other.py", "def other():\n    return 1\n"),
                ("pkg/cell.py", &source),
            ]);
            let dir = tempfile::tempdir().unwrap();
            for (path, content) in &files {
                let file = dir.path().join(path);
                std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                std::fs::write(file, content).unwrap();
            }
            let check = |files: &Modules| {
                let disk = disk_closure(dir.path(), "pkg/cell.py", true).unwrap();
                let mut expected = vec!["pkg/cell.py"];
                // Explicit `from` targets remain dependencies, but the package
                // stays a junction: unrelated re-exports are not expanded.
                if import.starts_with("from ") {
                    expected.push("pkg/routing/__init__.py");
                }
                expected.push("pkg/routing/bundle.py");
                assert_eq!(
                    closure_names("pkg/cell.py", files),
                    expected,
                    "{import}: the used implementation is followed, not unrelated exports"
                );
                assert_eq!(
                    disk.files
                        .iter()
                        .map(|file| file.path.as_str())
                        .collect::<Vec<_>>(),
                    closure_names("pkg/cell.py", files),
                    "{import}: disk and in-memory closures agree"
                );
                let hash = fingerprint("pkg/cell.py", files).unwrap();
                assert_eq!(disk.fingerprint, hash, "{import}");
                hash
            };
            let before = check(&files);
            let edited = b"def route_bundle():\n    return 2\n";
            files.insert("pkg/routing/bundle.py".to_owned(), edited.to_vec());
            std::fs::write(dir.path().join("pkg/routing/bundle.py"), edited).unwrap();
            let after = check(&files);
            assert_ne!(
                before, after,
                "{import}: implementation edits invalidate the cell"
            );
            let unrelated = b"def other():\n    return 2\n";
            files.insert("pkg/routing/other.py".to_owned(), unrelated.to_vec());
            std::fs::write(dir.path().join("pkg/routing/other.py"), unrelated).unwrap();
            assert_eq!(
                after,
                check(&files),
                "{import}: unrelated exports do not invalidate the cell"
            );
        }
    }

    #[test]
    fn an_attribute_read_on_a_reexported_object_keeps_its_defining_module() {
        let mut files = modules(&[
            ("pkg/__init__.py", "from .defaults import DEFAULT\n"),
            ("pkg/defaults.py", "DEFAULT = object()\n"),
            (
                "app.py",
                "from pkg import DEFAULT as settings\nUSES = settings.width\n",
            ),
        ]);
        assert_eq!(
            closure_names("app.py", &files),
            vec!["app.py", "pkg/defaults.py"]
        );
        let before = fingerprint("app.py", &files);
        files.insert("pkg/defaults.py".to_owned(), b"DEFAULT = None\n".to_vec());
        assert_ne!(before, fingerprint("app.py", &files));
    }

    fn closure_names(path: &str, files: &Modules) -> Vec<String> {
        closure(path, files, true).unwrap().into_iter().collect()
    }

    #[test]
    fn a_dependency_package_init_is_a_junction() {
        // `pkg/__init__.py` is the module being fingerprinted, so it is
        // expanded; the `pkg/shapes/` package it re-exports is reached as a
        // dependency, so it is a junction: its own re-exports are not followed,
        // and `rectangle.py` joins only when a symbol read resolves to it.
        let files = modules(&[
            (
                "pkg/__init__.py",
                "from .pad import pad\nfrom .shapes import *\n",
            ),
            ("pkg/pad.py", "def pad():\n    return 1\n"),
            (
                "pkg/shapes/__init__.py",
                "from .rectangle import rectangle\n",
            ),
            (
                "pkg/shapes/rectangle.py",
                "def rectangle():\n    return 1\n",
            ),
            ("app.py", "import pkg\nUSES = pkg.rectangle\n"),
        ]);
        assert_eq!(
            closure_names("pkg/__init__.py", &files),
            vec!["pkg/__init__.py", "pkg/pad.py", "pkg/shapes/__init__.py"],
            "the re-exported package is a junction, not expanded"
        );
        assert_eq!(
            closure_names("app.py", &files),
            vec!["app.py", "pkg/shapes/rectangle.py"],
            "a symbol read resolves through the junction to its defining module"
        );
    }

    #[test]
    fn a_lazy_import_module_call_is_not_an_edge() {
        // `importlib.import_module` in a function body runs only when the
        // function is called; at import time it names nothing.
        let files = modules(&[
            (
                "a.py",
                "import importlib\ndef f():\n    return importlib.import_module(\"b\")\n",
            ),
            ("b.py", ""),
        ]);
        assert_eq!(closure_names("a.py", &files), vec!["a.py"]);
    }

    #[test]
    fn an_edit_moves_every_importer_and_nothing_else() {
        let mut files = modules(&[
            ("pkg/__init__.py", ""),
            ("pkg/a.py", "from pkg.helpers import width\nUSES = width\n"),
            ("pkg/b.py", "x = 1\n"),
            ("pkg/helpers.py", "WIDTH = 1\n"),
        ]);
        let before = fingerprints(&files);
        files.insert("pkg/helpers.py".to_owned(), b"WIDTH = 2\n".to_vec());
        let after = fingerprints(&files);
        assert_ne!(before["pkg/a.py"], after["pkg/a.py"]);
        assert_ne!(before["pkg/helpers.py"], after["pkg/helpers.py"]);
        assert_eq!(before["pkg/b.py"], after["pkg/b.py"]);
    }

    #[test]
    fn a_sibling_imported_by_top_level_name_is_in_the_closure() {
        // `designs/cells.py` runs with `designs/` on `sys.path`.
        let files = modules(&[
            ("designs/cells.py", "import helpers\nUSES = helpers\n"),
            ("designs/helpers.py", "W = 1\n"),
            ("helpers.py", "W = 2\n"),
        ]);
        assert_eq!(
            closure_names("designs/cells.py", &files),
            vec!["designs/cells.py", "designs/helpers.py", "helpers.py"],
            "every base that resolves the name counts"
        );
    }

    #[test]
    fn the_disk_closure_reads_the_same_fingerprint() {
        let files = modules(&[
            ("pkg/__init__.py", "from . import a, b\nUSES = (a, b)\n"),
            ("pkg/a.py", "from .helpers import width\nUSES = width\n"),
            ("pkg/b.py", "import pkg.c\nUSES = pkg.c\n"),
            ("pkg/c.py", ""),
            (
                "pkg/helpers.py",
                "def width():\n    import os\n    return 1\n",
            ),
            (".hidden/x.py", "import pkg\n"),
        ]);
        let dir = tempfile::tempdir().unwrap();
        for (path, content) in &files {
            let file = dir.path().join(path);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, content).unwrap();
        }
        for path in ["pkg/__init__.py", "pkg/a.py", "pkg/b.py"] {
            let on_disk = disk_closure(dir.path(), path, true).unwrap();
            assert_eq!(
                Some(on_disk.fingerprint),
                fingerprint(path, &read_modules(dir.path()))
            );
            assert_eq!(
                on_disk
                    .files
                    .iter()
                    .map(|file| file.path.as_str())
                    .collect::<Vec<_>>(),
                closure_names(path, &files)
            );
            assert!(on_disk
                .files
                .iter()
                .all(|file| file.digest == digest(&files[&file.path])));
        }
        assert!(disk_closure(dir.path(), ".hidden/x.py", true).is_none());
        // A byte-order mark is not part of the source the imports are read
        // from.
        std::fs::write(
            dir.path().join("bom.py"),
            "\u{feff}import pkg.c\nUSES = pkg.c\n",
        )
        .unwrap();
        let bom = disk_closure(dir.path(), "bom.py", true).unwrap();
        assert!(bom.files.iter().any(|file| file.path == "pkg/c.py"));
        assert!(disk_closure(dir.path(), "pkg/missing.py", true).is_none());
    }

    /// A resolution is cached across walks, and the **walk** owns the
    /// re-check: a module appearing in a directory an earlier walk probed in
    /// vain must still be found, and move the fingerprint — which is also what
    /// makes [`disk_closure_cached`]'s fixpoint converge. Removing this
    /// re-check (a tempting "the walk checks anyway" optimisation) makes the
    /// re-walk return the same stale resolution and **loops forever**; this
    /// test hangs if it does.
    #[test]
    fn a_module_appearing_in_a_probed_directory_moves_the_fingerprint() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("a.py"), "import b\nUSES = b\n").unwrap();
        let mut cache = ScanCache::default();
        let before = disk_closure_cached(&mut cache, &root, "a.py", true).unwrap();
        assert_eq!(
            before
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["a.py"],
            "b.py does not exist yet"
        );
        assert!(!before.watched.is_empty(), "the probe is remembered");
        // Let the directory's mtime leave the tick the first walk read it in.
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::write(root.join("b.py"), "W = 1\n").unwrap();
        let after = disk_closure_cached(&mut cache, &root, "a.py", true).unwrap();
        assert_eq!(
            after
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["a.py", "b.py"],
            "the cached resolution is re-checked against the probed directory"
        );
        assert_ne!(before.fingerprint, after.fingerprint);
    }

    /// Python follows a symlink to a module, so the closure and its fingerprint
    /// must follow it too. Directory listings expose the
    /// symlink's own file type; resolution has to inspect its target.
    #[cfg(unix)]
    #[test]
    fn a_symlinked_module_is_in_the_fingerprint_closure() {
        use std::os::unix::fs::symlink;

        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("cells.py"), "import helpers\nX = helpers.W\n").unwrap();
        std::fs::write(root.join("shared.py"), "W = 1\n").unwrap();
        symlink("shared.py", root.join("helpers.py")).unwrap();

        let closure = disk_closure(&root, "cells.py", true).unwrap();
        assert_eq!(
            closure
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["cells.py", "helpers.py"],
        );
    }

    /// A cached closure notices an edit made after it was computed.
    #[test]
    fn a_cached_closure_notices_an_edit_even_within_a_tick() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let mut cache = ScanCache::default();
        let before = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::write(root.join("helpers.py"), "W = 22222\n").unwrap();
        let after = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_ne!(before.fingerprint, after.fingerprint);
    }

    /// A walk that reaches a module with a cached closure reuses it, and an
    /// edit to that module still reaches the importer's fingerprint.
    #[test]
    fn a_cached_dependency_closure_is_reused_and_invalidated() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("base.py"), "B = 1\n").unwrap();
        std::fs::write(root.join("dependency.py"), "import base\nD = base.B\n").unwrap();
        std::fs::write(
            root.join("cells.py"),
            "import dependency\nX = dependency.D\n",
        )
        .unwrap();
        let mut cache = ScanCache::default();
        let dependency = disk_closure_cached(&mut cache, &root, "dependency.py", true).unwrap();
        assert_eq!(
            dependency
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["base.py", "dependency.py"],
        );
        let before = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(
            before
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["base.py", "cells.py", "dependency.py"],
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::write(root.join("base.py"), "B = 22222\n").unwrap();
        let after = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_ne!(before.fingerprint, after.fingerprint);
        assert_eq!(
            after
                .files
                .iter()
                .find(|file| file.path == "base.py")
                .expect("base.py is in the closure")
                .digest,
            digest(b"B = 22222\n"),
        );
    }

    #[test]
    fn a_module_that_does_not_parse_names_nothing() {
        let files = modules(&[("a.py", "import b\ndef broken(:\n"), ("b.py", "")]);
        assert_eq!(closure_names("a.py", &files), vec!["a.py"]);
    }

    #[test]
    fn a_package_in_site_packages_fingerprints_within_its_own_package() {
        for container in ["site-packages", "dist-packages"] {
            let dir = tempfile::tempdir().unwrap();
            let sp = dir.path().canonicalize().unwrap().join(container);
            std::fs::create_dir_all(sp.join("pkg")).unwrap();
            std::fs::create_dir_all(sp.join("numpy")).unwrap();
            std::fs::write(sp.join("pkg/__init__.py"), "").unwrap();
            std::fs::write(sp.join("pkg/helpers.py"), "W = 1\n").unwrap();
            std::fs::write(
                sp.join("pkg/cells.py"),
                "import numpy.core\nfrom pkg.helpers import W\nX = (W, numpy.core.N)\n",
            )
            .unwrap();
            std::fs::write(sp.join("numpy/__init__.py"), "").unwrap();
            std::fs::write(sp.join("numpy/core.py"), "N = 1\n").unwrap();
            std::fs::write(
                sp.join("standalone.py"),
                "import numpy.core\nX = numpy.core.N\n",
            )
            .unwrap();

            let mut cache = ScanCache::default();
            let before = disk_closure_cached(&mut cache, &sp, "pkg/cells.py", false).unwrap();
            assert_eq!(
                before
                    .files
                    .iter()
                    .map(|file| file.path.as_str())
                    .collect::<Vec<_>>(),
                vec!["pkg/cells.py", "pkg/helpers.py"],
                "sibling installed packages in {container} must not enter the closure"
            );
            assert!(
                before.watched.iter().all(|vouch| vouch.dir != sp),
                "{container} itself must not be watched"
            );

            // Editing a sibling installed package does not move the fingerprint.
            std::thread::sleep(std::time::Duration::from_millis(5));
            std::fs::write(sp.join("numpy/core.py"), "N = 9999\n").unwrap();
            let after_sibling =
                disk_closure_cached(&mut cache, &sp, "pkg/cells.py", false).unwrap();
            assert_eq!(before.fingerprint, after_sibling.fingerprint);

            // Editing a module inside the same package still moves it.
            std::thread::sleep(std::time::Duration::from_millis(5));
            std::fs::write(sp.join("pkg/helpers.py"), "W = 2222\n").unwrap();
            let after_own = disk_closure_cached(&mut cache, &sp, "pkg/cells.py", false).unwrap();
            assert_ne!(before.fingerprint, after_own.fingerprint);

            // A top-level single-file module in site-packages follows no siblings.
            let single = disk_closure_cached(&mut cache, &sp, "standalone.py", false).unwrap();
            assert_eq!(
                single
                    .files
                    .iter()
                    .map(|file| file.path.as_str())
                    .collect::<Vec<_>>(),
                vec!["standalone.py"]
            );
        }
    }

    #[test]
    fn scan_cache_analysis_and_disk_closure_interoperate() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(
            root.join("cells.py"),
            "import gdsfactory as gf\n@gf.cell\ndef box(layer='WG'):\n    return layer\n",
        )
        .unwrap();

        // 1. Fingerprint first (populates SymbolFacts only), then full analysis (lazy).
        let mut cache = ScanCache::default();
        let fp = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        let analysis = cache.analysis(&root, &root.join("cells.py")).unwrap();
        assert_eq!(analysis.pcells.len(), 1);
        assert!(analysis.layer_names.contains("WG"));
        let fp_after = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(fp.fingerprint, fp_after.fingerprint);

        // 2. Analysis first (populates both Analysis and SymbolFacts), then fingerprint.
        let mut cache2 = ScanCache::default();
        let analysis2 = cache2.analysis(&root, &root.join("cells.py")).unwrap();
        assert_eq!(analysis2.pcells.len(), 1);
        let fp2 = disk_closure_cached(&mut cache2, &root, "cells.py", true).unwrap();
        assert_eq!(fp.fingerprint, fp2.fingerprint);
    }

    #[test]
    fn a_pycache_appearing_in_a_watched_dir_keeps_cached_links_valid() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("a.py"), "import missing_mod\nX = missing_mod\n").unwrap();

        let mut cache = ScanCache::default();
        let before = disk_closure_cached(&mut cache, &root, "a.py", true).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::create_dir(root.join("__pycache__")).unwrap();
        let after = disk_closure_cached(&mut cache, &root, "a.py", true).unwrap();
        assert_eq!(before.fingerprint, after.fingerprint);
        assert_eq!(after.files.len(), 1);
    }

    #[test]
    fn closures_reusing_a_symbol_resolution_follow_its_edits() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::create_dir(root.join("pkg")).unwrap();
        std::fs::write(root.join("pkg/__init__.py"), "from .impl import width\n").unwrap();
        std::fs::write(root.join("pkg/impl.py"), "width = 1\n").unwrap();
        for name in ["a.py", "b.py", "c.py"] {
            std::fs::write(root.join(name), "from pkg import width\nX = width\n").unwrap();
        }
        let mut cache = ScanCache::default();
        let first = disk_closure_cached(&mut cache, &root, "a.py", true).unwrap();
        assert!(first.files.iter().any(|file| file.path == "pkg/impl.py"));
        let second = disk_closure_cached(&mut cache, &root, "b.py", true).unwrap();
        assert!(second.files.iter().any(|file| file.path == "pkg/impl.py"));

        // Same directory entries, new content: the next closure resolving the
        // same symbol must see the re-exporting module's new definition.
        std::fs::write(root.join("pkg/__init__.py"), "width = 5\n").unwrap();
        let third = disk_closure_cached(&mut cache, &root, "c.py", true).unwrap();
        assert!(third
            .files
            .iter()
            .any(|file| file.path == "pkg/__init__.py"));
        assert!(!third.files.iter().any(|file| file.path == "pkg/impl.py"));
    }

    #[test]
    fn a_cached_symbol_resolution_follows_file_edits() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::create_dir(root.join("pkg")).unwrap();
        std::fs::write(root.join("pkg/__init__.py"), "from .impl import width\n").unwrap();
        std::fs::write(root.join("pkg/impl.py"), "width = 1\n").unwrap();
        let mut cache = ScanCache::default();
        let bases = vec![String::new()];
        let resolve = |cache: &mut ScanCache| {
            cache.resolve_symbol_cached(&root, "pkg", "width", &bases, PackageScope::Project)
        };
        assert_eq!(resolve(&mut cache).as_deref(), Some("pkg/impl.py"));
        assert_eq!(resolve(&mut cache).as_deref(), Some("pkg/impl.py"));

        // Same directory entries, new content: the cached module facts must
        // invalidate the resolution.
        std::fs::write(root.join("pkg/__init__.py"), "width = 5\n").unwrap();
        cache.generation += 1;
        assert_eq!(resolve(&mut cache).as_deref(), Some("pkg/__init__.py"));
    }

    #[test]
    fn a_missing_nested_import_is_watched_at_its_nearest_existing_ancestor() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("a.py"), "import ghost.sub.mod\nX = ghost\n").unwrap();
        let closure = disk_closure(&root, "a.py", true).unwrap();
        assert_eq!(
            closure
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["a.py"]
        );
        assert!(
            closure.watched.iter().any(|vouch| vouch.dir == root),
            "the missing nested package falls back to the existing root: {:?}",
            closure.watched.iter().map(|v| &v.dir).collect::<Vec<_>>()
        );
        assert!(closure.watched.iter().all(|vouch| vouch.dir.exists()));
    }

    #[test]
    fn a_cached_probe_follows_a_module_becoming_a_package() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("cells.py"), "import helpers\nX = helpers.W\n").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        let mut cache = ScanCache::default();
        let before = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(
            before
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["cells.py", "helpers.py"]
        );

        // The probed candidate changes kind: the package `__init__` wins over
        // the module that was found when the probe was cached.
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::remove_file(root.join("helpers.py")).unwrap();
        std::fs::create_dir(root.join("helpers")).unwrap();
        std::fs::write(root.join("helpers/__init__.py"), "W = 2\n").unwrap();
        let after = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(
            after
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["cells.py", "helpers/__init__.py"]
        );
        assert_ne!(before.fingerprint, after.fingerprint);

        // And back: the cached package probe is dropped when it disappears.
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::remove_dir_all(root.join("helpers")).unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        let back = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(
            back.files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            vec!["cells.py", "helpers.py"]
        );
        assert_eq!(before.fingerprint, back.fingerprint);
    }

    #[test]
    fn a_cached_symbol_resolution_notices_a_new_module() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::create_dir(root.join("pkg")).unwrap();
        std::fs::write(root.join("pkg/__init__.py"), "from .impl import width\n").unwrap();
        std::fs::write(root.join("pkg/impl.py"), "width = 1\n").unwrap();
        let mut cache = ScanCache::default();
        let bases = vec![String::new()];
        let resolve = |cache: &mut ScanCache| {
            cache.resolve_symbol_cached(&root, "pkg", "width", &bases, PackageScope::Project)
        };
        assert_eq!(resolve(&mut cache).as_deref(), Some("pkg/impl.py"));

        // A package `pkg/width/` appearing in a directory the cached
        // resolution probed shadows the re-exported symbol.
        std::thread::sleep(std::time::Duration::from_millis(5));
        std::fs::create_dir(root.join("pkg/width")).unwrap();
        std::fs::write(root.join("pkg/width/__init__.py"), "width = 2\n").unwrap();
        cache.generation += 1;
        assert_eq!(
            resolve(&mut cache).as_deref(),
            Some("pkg/width/__init__.py")
        );
    }

    #[quickcheck]
    fn qc_cached_closure_matches_fresh_closure(edges: Vec<(u8, u8)>, start: u8) -> bool {
        let count = 4usize;
        let start_index = usize::from(start) % count;
        let mut imports: Vec<Vec<usize>> = vec![Vec::new(); count];
        for (from, to) in edges.into_iter().take(12) {
            let from = usize::from(from) % count;
            let to = usize::from(to) % count;
            if from != to {
                imports[from].push(to);
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        if std::fs::write(root.join("pyproject.toml"), "").is_err() {
            return false;
        }
        for (index, targets) in imports.iter().enumerate() {
            let mut source = String::new();
            for target in targets {
                source.push_str(&format!("import m{target}\n"));
            }
            source.push_str(&format!("X{index} = 1\n"));
            if std::fs::write(root.join(format!("m{index}.py")), source).is_err() {
                return false;
            }
        }
        let start = format!("m{start_index}.py");
        let expected = disk_closure(&root, &start, true);
        let mut cache = ScanCache::default();
        let first = disk_closure_cached(&mut cache, &root, &start, true);
        let second = disk_closure_cached(&mut cache, &root, &start, true);
        first == expected && second == expected
    }

    #[test]
    fn a_validation_scope_validates_once_until_it_ends() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let mut cache = ScanCache::default();
        cache.begin_validation_scope();
        let before = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        std::fs::write(root.join("helpers.py"), "W = 22\n").unwrap();
        let during = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(
            before.fingerprint, during.fingerprint,
            "a scope keeps the validated closure until it ends"
        );
        cache.end_validation_scope();
        let after = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_ne!(before.fingerprint, after.fingerprint);
        std::fs::write(root.join("helpers.py"), "W = 333\n").unwrap();
        let later = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_ne!(after.fingerprint, later.fingerprint);
    }

    #[test]
    fn nested_validation_scopes_share_a_generation_until_the_outermost_ends() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let mut cache = ScanCache::default();
        cache.begin_validation_scope();
        cache.begin_validation_scope();
        let before = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        std::fs::write(root.join("helpers.py"), "W = 22\n").unwrap();
        cache.end_validation_scope();
        let during = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_eq!(before.fingerprint, during.fingerprint);
        cache.end_validation_scope();
        let after = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        assert_ne!(before.fingerprint, after.fingerprint);
    }

    #[test]
    fn a_validation_scope_does_not_batch_another_thread() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("pyproject.toml"), "").unwrap();
        std::fs::write(root.join("helpers.py"), "W = 1\n").unwrap();
        std::fs::write(root.join("cells.py"), "from helpers import W\nX = W\n").unwrap();
        let mut cache = ScanCache::default();
        cache.begin_validation_scope();
        let before = disk_closure_cached(&mut cache, &root, "cells.py", true).unwrap();
        std::fs::write(root.join("helpers.py"), "W = 22\n").unwrap();
        let changed = std::thread::scope(|threads| {
            let root = &root;
            threads
                .spawn(move || {
                    disk_closure_cached(&mut cache, root, "cells.py", true)
                        .unwrap()
                        .fingerprint
                })
                .join()
                .unwrap()
        });
        assert_ne!(before.fingerprint, changed);
    }
}
