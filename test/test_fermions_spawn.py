"""Spawned Gloo ranks for the fermion tests: the helper shared by every test file that runs a
distributed job (test_fermions_rex, _rex_distributed, _pg_driver, _pg_training, _pg_review,
_pg_measure), and the tests of the helper itself.

`spawn_ranks(fn, world_size, args)` runs fn(rank, world_size, port, *args) on world_size spawned
processes, as mp.spawn does, with two differences.

- The c10d store of the env:// rendezvous is hosted by THIS process, on a port it binds before the
  spawn and holds until every rank has exited (torchelastic's agent store, what torchrun does:
  TORCHELASTIC_USE_AGENT_STORE=True makes every rank a client of it). The helper it replaces
  (`_free_port`: bind port 0, close, return the number; rank 0 bound the number again seconds
  later, after its imports) left the port free in between, so any process on the node could take it
  meanwhile, or the ranks of two runs could meet on one store. The port is drawn from
  [20000, 29000), below the kernel's ephemeral range: no other process is handed it implicitly (as
  the local port of a connection) or by a free-port helper of its own.
- A run still alive after `deadline_s` fails with the Python stacks of all threads of every live rank
  (faulthandler on SIGUSR1, one file per rank, quoted in the AssertionError) and the number of store
  clients (more than world_size: ranks of another run joined this store; fewer: a rank never reached
  the rendezvous), instead of a bare timeout: the ranks used to be killed with SIGKILL and left no
  trace (job 66238339, test_fermions_rex_distributed).

Exceptions as mp.spawn: ProcessRaisedException (a rank raised, the others are terminated),
ProcessExitedException (a rank died). NEOQCD_SKIP_GLOO=1 skips the tests below that spawn.
"""

import faulthandler
import os
import random
import signal
import socket
import tempfile
import time
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.multiprocessing.spawn import ProcessRaisedException

# below the ephemeral ranges (Linux default 32768, macOS 49152) and torchrun's 29400 / 29500
PORT_RANGE = (20000, 29000)
DEADLINE_S = 600.0
_STACK_FILE = None  # this rank's dump file: faulthandler writes to its descriptor from the handler


def _ephemeral_low():
    """The lowest port the kernel hands out implicitly (Linux: /proc; elsewhere the Linux default)."""
    try:
        return int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 32768


def port_range():
    """(low, high) of the drawn ports, or None (an unusual ephemeral range leaves no room below it:
    the kernel then chooses, the port is held all the same)."""
    low, high = PORT_RANGE[0], min(PORT_RANGE[1], _ephemeral_low())
    return (low, high) if high - low >= 1000 else None


def _in_use(exc):
    text = str(exc).lower()
    return "address already in use" in text or "eaddrinuse" in text


def held_store(attempts=100):
    """A c10d TCPStore server in this process on a free port of `port_range()` (random draws; a port
    in use is skipped). Returns (store, port); the port stays held as long as the store lives."""
    span = port_range()
    draw = random.SystemRandom()
    last = None
    for _ in range(attempts):
        port = 0 if span is None else draw.randrange(*span)
        try:
            store = dist.TCPStore("127.0.0.1", port, is_master=True, timeout=timedelta(seconds=60),
                                  wait_for_workers=False)
        except RuntimeError as exc:
            if not _in_use(exc):
                raise
            last = exc
            continue
        return store, port if port else int(store.port)
    raise RuntimeError(f"no free rendezvous port in {span} after {attempts} draws: {last}")


def rank_environment(rank, world_size, port):
    """The env:// variables of one rank: a client of the store this process holds on `port`."""
    return {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": str(rank), "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world_size), "TORCHELASTIC_USE_AGENT_STORE": "True",
            "TORCHELASTIC_RESTART_COUNT": "0"}


def _entry(rank, fn, world_size, port, args, stack_dir):
    global _STACK_FILE
    _STACK_FILE = open(Path(stack_dir) / f"rank{rank}.stacks", "w")
    faulthandler.register(signal.SIGUSR1, file=_STACK_FILE, all_threads=True)
    os.environ.update(rank_environment(rank, world_size, port))
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if os.uname().sysname == "Darwin" else "lo")
    fn(rank, world_size, port, *args)


def _blocked_report(context, store, world_size, stack_dir, deadline_s):
    """The failure message of a run past its deadline: which ranks are alive, the store clients, and
    the Python stacks of every live rank (asked with SIGUSR1 before the ranks are killed)."""
    alive = [r for r, proc in enumerate(context.processes) if proc.is_alive()]
    for r in alive:
        try:
            os.kill(context.processes[r].pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
    time.sleep(3.0)  # faulthandler writes from the C signal handler: a rank blocked in C++ answers too
    try:
        clients = int(store.add("init/", 0))  # each rank's TCPStore client adds 1 when it connects
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        clients = f"unknown ({type(exc).__name__}: {exc})"
    lines = [f"distributed run still alive after {deadline_s} s (rank blocked?): ranks {alive} of {world_size} "
             f"alive; store clients {clients} (expected {world_size}: more = ranks of another run joined "
             f"this store, fewer = a rank never reached the rendezvous)"]
    for r in alive:
        path = Path(stack_dir) / f"rank{r}.stacks"
        text = path.read_text(errors="replace").strip() if path.exists() else ""
        lines.append(f"--- rank {r} (pid {context.processes[r].pid}), Python stacks of all threads:\n"
                     f"{text or '(none: the rank had not installed its handler yet, i.e. it was still starting)'}")
    return "\n".join(lines)


def spawn_ranks(fn, world_size, args=(), deadline_s=DEADLINE_S):
    """fn(rank, world_size, port, *args) on world_size spawned ranks whose env:// rendezvous goes
    through a store held by this process (module docstring); returns when every rank has exited.
    ProcessRaisedException / ProcessExitedException as mp.spawn; AssertionError with the stacks of
    the live ranks past `deadline_s`."""
    store, port = held_store()
    with tempfile.TemporaryDirectory(prefix="neoqcd_ranks_") as stack_dir:
        context = mp.start_processes(_entry, args=(fn, world_size, port, tuple(args), stack_dir),
                                     nprocs=world_size, join=False, start_method="spawn")
        deadline = time.monotonic() + deadline_s
        try:
            #  [s0]->[s1]->[s1]->[s2]   join, wait, join, done
            while not context.join(timeout=1.0):
                if time.monotonic() > deadline:
                    raise AssertionError(_blocked_report(context, store, world_size, stack_dir, deadline_s))
        finally:
            for proc in context.processes:
                if proc.is_alive():
                    proc.kill()
                proc.join()
    del store  # the port is released only now, every rank having exited


# ---- tests of the helper ------------------------------------------------------------------------
def _sum_worker(rank, world_size, port, out_dir):
    dist.init_process_group("gloo")
    try:
        total = torch.tensor([rank + 1.0], dtype=torch.float64)
        dist.all_reduce(total)
        (Path(out_dir) / f"rank{rank}.txt").write_text(f"{total.item()} {os.environ['MASTER_PORT']}")
    finally:
        dist.destroy_process_group()


def _failing_worker(rank, world_size, port):
    if rank == 1:
        raise ValueError("injected on rank 1")


def _blocking_worker(rank, world_size, port):
    if rank == 1:
        time.sleep(3600.0)


class HeldPortTest(unittest.TestCase):
    def test_port_is_held_distinct_and_below_the_ephemeral_range(self):
        a, port_a = held_store()
        b, port_b = held_store()
        self.assertNotEqual(port_a, port_b)
        span = port_range()
        for port in (port_a, port_b):
            if span is not None:
                self.assertTrue(span[0] <= port < span[1], (port, span))
            with socket.socket() as sock, self.assertRaises(OSError):  # held: nobody else can bind it
                sock.bind(("127.0.0.1", port))
        del a, b


@unittest.skipIf(os.environ.get("NEOQCD_SKIP_GLOO"), "NEOQCD_SKIP_GLOO set")
class SpawnRanksTest(unittest.TestCase):
    def test_rendezvous_through_the_held_store(self):
        """Three ranks meet on the parent's store (every rank a client) and all-reduce."""
        with tempfile.TemporaryDirectory() as tmp:
            spawn_ranks(_sum_worker, 3, (tmp,))
            got = [(Path(tmp) / f"rank{r}.txt").read_text().split() for r in range(3)]
        self.assertEqual([g[0] for g in got], ["6.0"] * 3)
        self.assertEqual(len({g[1] for g in got}), 1)

    def test_a_raising_rank_raises_in_the_parent(self):
        with self.assertRaisesRegex(ProcessRaisedException, "injected on rank 1"):
            spawn_ranks(_failing_worker, 2)

    def test_deadline_reports_the_stacks_of_the_blocked_rank(self):
        """Rank 0 returns, rank 1 sleeps: past the deadline the message names rank 1 alone and quotes
        its stack (the frame of _blocking_worker, from the faulthandler dump)."""
        with self.assertRaises(AssertionError) as ctx:
            spawn_ranks(_blocking_worker, 2, deadline_s=45.0)
        message = str(ctx.exception)
        self.assertIn("ranks [1] of 2 alive", message)
        self.assertIn("_blocking_worker", message)
        self.assertIn("store clients 0", message)


if __name__ == "__main__":
    unittest.main()
