"""Power-loss model: record the file system calls of a memd process, then
build the disk states that a power cut at any moment permits.

A killed process loses nothing that it wrote: the page cache survives it. A
power cut keeps only what an fsync covered. For the rest, this model permits:

  - file data that no fsync covered: missing, partial at 512-byte or 4 KiB
    boundaries, any subset of the sectors, or a file with its full size and
    zeros in it. Sectors persist in any order, also between files;
  - directory entries (create, mkdir, rename, link, unlink, rmdir) that no
    fsync of THAT directory covered: any subset of them. An fsync of a file
    does not persist its name, as POSIX says.

The unit of a tear is a 512-byte sector: a sector holds the old or the new
bytes, never a mixture. A drive that lies about its flushes is not modelled.

Two recorders give the same Trace: Hooks (Python level: os.*, open - memd's
own files) and parse_strace (every call of the process, SQLite's included).
"""
from __future__ import annotations

import builtins
import copy
import io
import os
import re
import threading

SECTOR = 512


class Trace:
    """The calls on files under `root`, as operations on inodes.

    ops: (start, end, kind, *args) in the order the calls returned.
      creat|mkdir|link  dir name ino     unlink|rmdir  dir name
      rename dir name dir2 name2         write  ino offset bytes
      trunc  ino size                    fsync  ino (a file or a directory)
      mark   line (a line of the journal, which is outside `root`)
    An fsync covers the calls that returned before it started."""

    def __init__(self, root: str, journal: str = "", cwd: str = "/"):
        self.root, self.journal, self.cwd = os.path.abspath(root), journal, cwd
        self.ops: list[tuple] = []
        self.thread = 0                # the thread whose call comes next, and
        self.threads: list[int] = []   # the thread of each of the ops
        self.dirs: dict[int, dict[str, int]] = {0: {}}
        self.size: dict[int, int] = {}
        self.fds: dict[int, list] = {}      # fd -> [ino | "J", position, append]
        self.names: dict[int, str] = {0: ""}   # ino -> its last path (for reports)
        self.partial = False   # files may appear unseen (SQLite's, for Hooks)
        self._ino = 0
        self._clock = 0
        self.initial: dict[str, bytes | None] = tree_of(self.root) if os.path.isdir(self.root) else {}
        for rel, data in self.initial.items():
            d, name = self._at(os.path.join(self.root, rel))
            ino = self._new(d, name, data is None)
            if data is not None:
                self.size[ino] = len(data)

    def tick(self) -> int:
        self._clock += 1
        return self._clock

    def _new(self, d: int, name: str, is_dir: bool) -> int:
        self._ino += 1
        self.dirs[d][name] = self._ino
        if is_dir:
            self.dirs[self._ino] = {}
        else:
            self.size[self._ino] = 0
        self.names[self._ino] = os.path.join(self.names[d], name)
        return self._ino

    def _abs(self, path: str, dirfd: int | None) -> str:
        if not os.path.isabs(path):
            if dirfd is None:
                base = self.cwd
            elif dirfd in self.fds:
                base = os.path.join(self.root, self.names[self.fds[dirfd][0]])
            else:
                return "/outside"
            path = os.path.join(base, path)
        return os.path.normpath(path)

    def _at(self, path: str, dirfd: int | None = None) -> tuple[int, str] | None:
        """(directory, name) of a path under the root (the root itself: 0, "")."""
        path = self._abs(path, dirfd)
        if path == self.root:
            return 0, ""
        if not path.startswith(self.root + os.sep):
            return None
        d = 0
        parts = path[len(self.root) + 1:].split(os.sep)
        for p in parts[:-1]:
            d = self.dirs[d][p]
        return d, parts[-1]

    def _op(self, start: int, kind: str, *args) -> None:
        self.ops.append((start, self.tick(), kind, *args))
        self.threads.append(self.thread)

    # each of these is one call that SUCCEEDED

    def open(self, start: int, fd: int, path: str, flags: int, dirfd: int | None = None) -> None:
        self.fds.pop(fd, None)
        if self.journal and self._abs(path, dirfd) == self.journal:
            self.fds[fd] = ["J", 0, True]
            return
        at = self._at(path, dirfd)
        if at is None:
            return
        d, name = at
        ino = self.dirs[d].get(name) if name else 0
        if ino is None:
            ino = self._new(d, name, False)
            self._op(start, "creat", d, name, ino)
        elif flags & os.O_TRUNC and self.size.get(ino):
            self.size[ino] = 0
            self._op(start, "trunc", ino, 0)
        self.fds[fd] = [ino, 0, bool(flags & os.O_APPEND)]

    def write(self, start: int, fd: int, data: bytes, offset: int | None = None) -> None:
        f = self.fds.get(fd)
        if f is None:
            return
        if f[0] == "J":
            self._op(start, "mark", data.decode())
            return
        at = offset if offset is not None else self.size[f[0]] if f[2] else f[1]
        if offset is None:
            f[1] = at + len(data)
        self.size[f[0]] = max(self.size[f[0]], at + len(data))
        self._op(start, "write", f[0], at, bytes(data))

    def seek(self, fd: int, position: int) -> None:
        if fd in self.fds:
            self.fds[fd][1] = position

    def dup(self, fd: int, new: int) -> None:
        self.fds.pop(new, None)
        if fd in self.fds:
            self.fds[new] = self.fds[fd]

    def close(self, fd: int) -> None:
        self.fds.pop(fd, None)

    def truncate(self, start: int, where: int | str, size: int) -> None:
        if isinstance(where, str):
            at = self._at(where)
            ino = None if at is None else self.dirs[at[0]][at[1]]
        else:
            ino = self.fds[where][0] if where in self.fds else None
        if ino is not None and ino != "J":
            self.size[ino] = size
            self._op(start, "trunc", ino, size)

    def fsync(self, start: int, fd: int) -> None:
        f = self.fds.get(fd)
        if f is not None and f[0] != "J":
            self._op(start, "fsync", f[0])

    def mkdir(self, start: int, path: str, dirfd: int | None = None) -> None:
        at = self._at(path, dirfd)
        if at is not None and at[1]:
            self._op(start, "mkdir", at[0], at[1], self._new(at[0], at[1], True))

    def unlink(self, start: int, path: str, dirfd: int | None = None) -> None:
        at = self._at(path, dirfd)
        if at is not None:
            if self.partial and at[1] not in self.dirs[at[0]]:
                return
            self.dirs[at[0]].pop(at[1])
            self._op(start, "unlink", *at)

    def rename(self, start: int, src: str, dst: str, sfd: int | None = None, dfd: int | None = None) -> None:
        a, b = self._at(src, sfd), self._at(dst, dfd)
        if a is None and b is None:
            return
        assert a is not None and b is not None, f"a rename across the data root: {src} {dst}"
        ino = self.dirs[b[0]][b[1]] = self.dirs[a[0]].pop(a[1])
        self.names[ino] = os.path.join(self.names[b[0]], b[1])
        self._op(start, "rename", *a, *b)

    def link(self, start: int, src: str, dst: str, sfd: int | None = None, dfd: int | None = None) -> None:
        a, b = self._at(src, sfd), self._at(dst, dfd)
        if a is None and b is None:
            return
        assert a is not None and b is not None, f"a link across the data root: {src} {dst}"
        ino = self.dirs[b[0]][b[1]] = self.dirs[a[0]][a[1]]
        self.names[ino] = os.path.join(self.names[b[0]], b[1])
        self._op(start, "link", *b, ino)

    def calls(self, skip: str = "/_cache") -> list[tuple | None]:
        """Each operation as (path, kind, arguments): with no inode number, so
        two recorders of one run can agree on it. None: a mark, or a cache."""
        out: list[tuple | None] = []
        for _s, _e, kind, *args in self.ops:
            path = "" if kind == "mark" else self.names[args[0]]
            names = [a for a in args if isinstance(a, str)]
            if kind == "mark" or skip in "/" + path or any(skip in f"/{path}/{n}" for n in names):
                out.append(None)
            else:
                out.append((path, kind, *(names or args[1:])))
        return out

    def without(self, k: int) -> Trace:
        """This trace, had the recorder missed operation `k`."""
        out = copy.copy(self)
        out.ops, out.threads = self.ops[:k] + self.ops[k + 1:], self.threads[:k] + self.threads[k + 1:]
        return out


def differences(a: Trace, b: Trace) -> list[str]:
    """Where two recorders of one run disagree about it, the caches aside.

    A recorder sees a call as an interval around the moment when the kernel
    does it. So each thread made the same calls in the same order. But for
    the calls of two threads, the order of the returns proves nothing: only a
    call that returned before another one started was before it."""
    def by_thread(t: Trace) -> dict[int, list[tuple]]:
        out: dict[int, list[tuple]] = {}
        for op, thread, call in zip(t.ops, t.threads, t.calls(), strict=True):
            if call is not None:
                out.setdefault(thread, []).append((call, op[0], op[1]))
        return out

    left, right = by_thread(a), by_thread(b)
    bad = []
    for thread in sorted({*left, *right}):
        x, y = ([call for call, _s, _e in side.get(thread, [])] for side in (left, right))
        if x != y:
            k = next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            bad.append(f"thread {thread}, call {k} of {len(x)} and {len(y)}: {x[k:k + 1]} and {y[k:k + 1]}")
    if bad:
        return bad
    pairs = [(p, q) for thread in left for p, q in zip(left[thread], right[thread])]
    for (p, p_start, _), (_, _, q_end) in pairs:
        for (other, _, o_end), (_, q_start, _) in pairs:
            if o_end < p_start and q_end < q_start:
                bad.append(f"{other} was before {p} in one, and after it in the other")
    return bad


def tree_of(root: str) -> dict[str, bytes | None]:
    """{relative path: content, or None for a directory}, parents first."""
    out: dict[str, bytes | None] = {}
    for dp, dirs, files in os.walk(root):
        dirs.sort()
        rel = os.path.relpath(dp, root)
        for d in dirs:
            out[os.path.normpath(os.path.join(rel, d))] = None
        for fn in sorted(files):
            with open(os.path.join(dp, fn), "rb") as f:
                out[os.path.normpath(os.path.join(rel, fn))] = f.read()
    return out


# ---------------------------------------------------------------- recorders


class Hooks:
    """Record the calls Python code makes, from inside the process. SQLite
    does its I/O in C: its files show nothing here but the unlinks of memd."""

    def __init__(self, trace: Trace):
        self.t = trace
        trace.partial = True
        self._lock = threading.RLock()
        self._saved: list[tuple] = []

    def install(self) -> None:
        t, lock = self.t, self._lock

        def patch(mod, name, record):
            real = getattr(mod, name)
            self._saved.append((mod, name, real))

            def call(*a, **kw):
                with lock:
                    start = t.tick()
                out = real(*a, **kw)
                with lock:
                    t.thread = threading.get_native_id()
                    record(start, out, *a, **kw)
                return out
            setattr(mod, name, call)
            return real

        def path(p):
            return os.fsdecode(os.fspath(p))

        patch(os, "open", lambda s, fd, p, flags, mode=0o777, *, dir_fd=None:
              t.open(s, fd, path(p), flags, dir_fd))
        patch(os, "write", lambda s, n, fd, data: t.write(s, fd, bytes(memoryview(data)[:n])))
        patch(os, "pwrite", lambda s, n, fd, data, off: t.write(s, fd, bytes(memoryview(data)[:n]), off))
        patch(os, "lseek", lambda s, pos, fd, *_: t.seek(fd, pos))
        patch(os, "fsync", lambda s, _o, fd: t.fsync(s, fd if isinstance(fd, int) else fd.fileno()))
        patch(os, "fdatasync", lambda s, _o, fd: t.fsync(s, fd if isinstance(fd, int) else fd.fileno()))
        patch(os, "ftruncate", lambda s, _o, fd, n: t.truncate(s, fd, n))
        patch(os, "truncate", lambda s, _o, p, n: t.truncate(s, p if isinstance(p, int) else path(p), n))
        patch(os, "mkdir", lambda s, _o, p, mode=0o777, *, dir_fd=None: t.mkdir(s, path(p), dir_fd))
        for name in ("unlink", "remove", "rmdir"):
            patch(os, name, lambda s, _o, p, *, dir_fd=None: t.unlink(s, path(p), dir_fd))
        for name in ("rename", "replace"):
            patch(os, name, lambda s, _o, a, b, *, src_dir_fd=None, dst_dir_fd=None:
                  t.rename(s, path(a), path(b), src_dir_fd, dst_dir_fd))
        patch(os, "link", lambda s, _o, a, b, *, src_dir_fd=None, dst_dir_fd=None, follow_symlinks=True:
              t.link(s, path(a), path(b), src_dir_fd, dst_dir_fd))
        # (before the fd is closed: its number may be another file's at once)
        real_close = os.close
        self._saved.append((os, "close", real_close))

        def close(fd):
            with lock:
                t.close(fd)
            real_close(fd)
        os.close = close

        real_open = io.open

        class Raw(io.FileIO):
            """A file whose writes, truncates and close go through os.*."""

            def write(self, b):
                view = memoryview(b).cast("B")
                return os.write(self.fileno(), view) if len(view) else 0

            def truncate(self, size=None):
                size = self.tell() if size is None else size
                os.ftruncate(self.fileno(), size)
                return size

            def seek(self, *a):
                pos = super().seek(*a)
                with lock:
                    t.seek(self.fileno(), pos)
                return pos

            def close(self):
                if not self.closed and self.closefd:
                    with lock:
                        t.close(self.fileno())
                super().close()

        def hooked_open(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None,
                        closefd=True, opener=None):
            if not set(mode) & set("wax+"):
                return real_open(file, mode, buffering, encoding, errors, newline, closefd, opener)
            raw = Raw(file, mode.replace("b", "").replace("t", ""), closefd,
                      opener or (lambda p, flags: os.open(p, flags, 0o666)))
            if "b" in mode and buffering == 0:
                return raw
            buf = io.BufferedRandom(raw) if "+" in mode else io.BufferedWriter(raw)
            return buf if "b" in mode else io.TextIOWrapper(buf, encoding or "utf-8", errors, newline)

        self._saved += [(builtins, "open", builtins.open), (io, "open", io.open)]
        builtins.open = io.open = hooked_open

    def uninstall(self) -> None:
        for mod, name, real in reversed(self._saved):
            setattr(mod, name, real)
        self._saved.clear()


STRACE_CALLS = ("openat,open,creat,write,pwrite64,writev,pwritev,pwritev2,ftruncate,truncate,fallocate,"
                "fsync,fdatasync,sync_file_range,sync,syncfs,rename,renameat,renameat2,link,linkat,symlink,"
                "symlinkat,unlink,unlinkat,mkdir,mkdirat,rmdir,close,dup,dup2,dup3,fcntl,lseek,sendfile,"
                "copy_file_range,splice,io_uring_setup,chdir,fchdir")


def strace_argv(out: str) -> list[str]:
    return ["strace", "-f", "-qq", "-xx", "-s", str(1 << 26), "-e", "signal=none",
            "-e", f"trace={STRACE_CALLS}", "-o", out]


_LINE = re.compile(r"^(\d+)\s+(?:<\.\.\. (\w+) resumed>(.*)|(\w+)\((.*))$", re.S)
_STR = re.compile(r'"((?:\\x[0-9a-f]{2})*)"(\.\.\.)?')


def _bytes(hexed: str) -> bytes:
    return bytes.fromhex(hexed.replace("\\x", ""))


def _dirfd(arg: str) -> int | None:
    return None if arg.strip() == "AT_FDCWD" else int(arg)


def parse_strace(path: str, trace: Trace) -> Trace:
    """Feed the calls of one traced process (all its threads) to `trace`."""
    open_calls: dict[str, tuple[int, str]] = {}
    with open(path, encoding="ascii") as f:
        for line in f:
            m = _LINE.match(line.rstrip("\n"))
            if m is None:
                continue
            pid, resumed, tail, name, body = m.groups()
            trace.thread = int(pid)
            if resumed is None:
                start = trace.tick()
                if body.endswith("<unfinished ...>"):
                    head = body[:-len("<unfinished ...>")]
                    open_calls[pid] = (start, head)
                    if name == "close":
                        # the kernel frees the number before the call returns:
                        # another thread may get it from an open that returns
                        # first, and the close must not drop that file
                        trace.close(int(head.strip(" )")))
                    continue
            else:
                start, head = open_calls.pop(pid)
                if resumed == "close":
                    continue   # (done when it started)
                name, body = resumed, head + tail
            args, _, ret = body.rpartition(" = ")
            if not ret or ret[0] in "-?" or not args.rstrip().endswith(")"):
                continue   # it failed, or the process ended in it
            _feed(trace, start, name, args.rstrip()[:-1], int(ret.split()[0], 0))
    return trace


def _feed(t: Trace, start: int, name: str, args: str, ret: int) -> None:
    strings = []
    for m in _STR.finditer(args):
        assert not m.group(2), "strace cut a string short"
        strings.append(_bytes(m.group(1)))
    plain = [a.strip() for a in _STR.sub("S", args).split(",")]
    paths = [os.fsdecode(s) for s in strings] if not name.startswith(("write", "pwrite")) else []
    if name in ("openat", "open", "creat"):
        flags = 0
        for word in (plain[2] if name == "openat" else plain[1]).split("|"):
            flags |= getattr(os, word, 0)
        if name == "creat":
            flags = os.O_CREAT | os.O_TRUNC | os.O_WRONLY
        t.open(start, ret, paths[0], flags, _dirfd(plain[0]) if name == "openat" else None)
    elif name in ("write", "pwrite64"):
        t.write(start, int(plain[0]), strings[0][:ret], int(plain[3]) if name == "pwrite64" else None)
    elif name in ("writev", "pwritev", "pwritev2"):
        off = None if name == "writev" else int(plain[-1 if name == "pwritev" else -2])
        t.write(start, int(plain[0]), b"".join(strings)[:ret], off)
    elif name in ("fsync", "fdatasync"):
        t.fsync(start, int(plain[0]))
    elif name == "ftruncate":
        t.truncate(start, int(plain[0]), int(plain[1]))
    elif name == "truncate":
        t.truncate(start, paths[0], int(plain[1]))
    elif name in ("mkdir", "mkdirat"):
        t.mkdir(start, paths[0], _dirfd(plain[0]) if name == "mkdirat" else None)
    elif name in ("unlink", "rmdir", "unlinkat"):
        t.unlink(start, paths[0], _dirfd(plain[0]) if name == "unlinkat" else None)
    elif name in ("rename", "link"):
        getattr(t, name)(start, paths[0], paths[1])
    elif name in ("renameat", "renameat2", "linkat"):
        getattr(t, name.rstrip("2").removesuffix("at"))(start, paths[0], paths[1],
                                                        _dirfd(plain[0]), _dirfd(plain[2]))
    elif name == "close":
        t.close(int(plain[0]))
    elif name in ("dup", "dup2", "dup3"):
        t.dup(int(plain[0]), ret)
    elif name == "fcntl":
        if plain[1].startswith("F_DUPFD"):
            t.dup(int(plain[0]), ret)
    elif name == "lseek":
        t.seek(int(plain[0]), ret)
    elif name in ("chdir", "fchdir"):
        raise AssertionError("the traced process changed its directory")
    elif plain and plain[0].isdigit() and int(plain[0]) in t.fds or any(t._at(p) for p in paths):
        raise AssertionError(f"{name}() on a file of the data root: this model does not know it")


# ---------------------------------------------------------------- the disk


class Disk:
    """What is durable, and what waits for an fsync, after a prefix of the
    operations of a trace."""

    def __init__(self, trace: Trace):
        self.files: dict[int, tuple[bytearray, list]] = {}
        self.dirs: dict[int, tuple[dict[str, int], list]] = {0: ({}, [])}
        where = {"": 0}
        for n, (rel, data) in enumerate(trace.initial.items(), 1):   # (numbered as Trace does)
            where[rel] = n
            self.dirs[where[os.path.dirname(rel)]][0][os.path.basename(rel)] = n
            if data is None:
                self.dirs[n] = ({}, [])
            else:
                self.files[n] = (bytearray(data), [])

    def apply(self, op: tuple) -> None:
        start, _end, kind, *a = op
        if kind == "fsync":
            isdir = a[0] in self.dirs
            durable, pending = (self.dirs if isdir else self.files)[a[0]]
            covered = [p for p in pending if p[1] < start]
            pending[:] = [p for p in pending if p[1] >= start]
            for p in covered:
                (_entry if isdir else _data)(durable, p)
        elif kind in ("write", "trunc"):
            self.files[a[0]][1].append(op)
        elif kind != "mark":
            if kind == "creat":
                self.files[a[2]] = (bytearray(), [])
            elif kind == "mkdir":
                self.dirs[a[2]] = ({}, [])
            elif kind == "rename":
                assert a[0] == a[2], "a rename between two directories"
                ino = _live(self.dirs[a[0]])[a[1]]
                op = (*op, ino)
            self.dirs[a[0]][1].append(op)

    def pending(self) -> int:
        return sum(len(p) for _d, p in self.files.values()) + sum(len(p) for _d, p in self.dirs.values())

    def state(self, names: str, data: str, rng) -> dict[str, bytes | None]:
        """One permitted state. names: all | none | prefix | some; data: all |
        none | zero | prefix | sectors | blocks | mixed (one of them per file)."""
        out: dict[str, bytes | None] = {}
        todo = [(0, "")]
        while todo:
            d, path = todo.pop()
            entries, waiting = self.dirs[d]
            entries = dict(entries)
            cut = rng.randint(0, len(waiting)) if names == "prefix" else 0
            for k, op in enumerate(waiting):
                if names == "all" or (names == "prefix" and k < cut) or (names == "some" and rng.random() < 0.5):
                    _entry(entries, op)
            for name, ino in sorted(entries.items()):
                rel = os.path.join(path, name)
                if ino in self.dirs:
                    out[rel] = None
                    todo.append((ino, rel))
                else:
                    how = data if data != "mixed" else rng.choice(
                        ("all", "none", "zero", "prefix", "sectors", "blocks"))
                    out[rel] = self._content(ino, how, rng)
        return out

    def _content(self, ino: int, how: str, rng) -> bytes:
        durable, waiting = self.files[ino]
        if how == "none" or not waiting:
            return bytes(durable)
        buf = bytearray(durable)
        if how == "all":
            for op in waiting:
                _data(buf, op)
            return bytes(buf)
        if how == "prefix":   # in order, the last one torn at a sector
            cut = rng.randint(0, len(waiting) - 1)
            for op in waiting[:cut]:
                _data(buf, op)
            op = waiting[cut]
            if op[2] == "write":
                pieces = list(_pieces(op, SECTOR))
                for off, piece in pieces[:rng.randint(0, len(pieces))]:
                    _put(buf, off, piece)
            return bytes(buf)
        # a truncate not yet durable: the state before it, or after it
        while any(op[2] == "trunc" for op in waiting):
            at = next(k for k, op in enumerate(waiting) if op[2] == "trunc")
            if rng.random() < 0.5:
                waiting = waiting[:at]
            else:
                for op in waiting[:at + 1]:
                    _data(buf, op)
                waiting = waiting[at + 1:]
        top = max([len(buf)] + [op[4] + len(op[5]) for op in waiting])
        if how != "zero":
            # a sector reaches the disk as the page cache holds it at some
            # moment: with the first n of the writes to it, for one n
            share = rng.choice((0.2, 0.5, 0.8, 0.95))
            units: dict[int, list] = {}
            for op in waiting:
                unit = SECTOR if how != "blocks" else 4096
                for off, piece in _pieces(op, unit):
                    units.setdefault(off // unit, []).append((off, piece))
            for pieces in units.values():
                if rng.random() < share:
                    for off, piece in pieces[:rng.randint(1, len(pieces)) if rng.random() < 0.3 else None]:
                        _put(buf, off, piece)
        if how == "zero" or rng.random() < 0.5:   # the size persisted, not all of the data
            buf.extend(bytes(max(0, top - len(buf))))
        return bytes(buf)


def _live(d: tuple[dict[str, int], list]) -> dict[str, int]:
    entries = dict(d[0])
    for op in d[1]:
        _entry(entries, op)
    return entries


def _entry(entries: dict[str, int], op: tuple) -> None:
    kind, a = op[2], op[3:]
    if kind == "rename":
        entries.pop(a[1], None)
        entries[a[3]] = a[4]
    elif kind == "unlink":
        entries.pop(a[1], None)
    else:
        entries[a[1]] = a[2]


def _data(buf: bytearray, op: tuple) -> None:
    if op[2] == "trunc":
        del buf[op[4]:]
        buf.extend(bytes(op[4] - len(buf)))
    else:
        _put(buf, op[4], op[5])


def _put(buf: bytearray, off: int, data: bytes) -> None:
    if off > len(buf):
        buf.extend(bytes(off - len(buf)))
    buf[off:off + len(data)] = data


def _pieces(op: tuple, unit: int):
    off, data = op[4], op[5]
    i = 0
    while i < len(data):
        n = unit - (off + i) % unit
        yield off + i, data[i:i + n]
        i += n


def write_tree(root: str, tree: dict[str, bytes | None]) -> None:
    os.makedirs(root)
    for rel, data in tree.items():
        p = os.path.join(root, rel)
        if data is None:
            os.makedirs(p, exist_ok=True)
        else:
            fd = os.open(p, os.O_WRONLY | os.O_CREAT, 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
