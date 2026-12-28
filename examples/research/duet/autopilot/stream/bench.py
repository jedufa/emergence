"""One feeder process, six logical lanes, a bounded shared-memory ring and one observer."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import contextmanager
from hashlib import sha256
from math import ceil
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import struct
import tempfile
import time

from .wire import VECTOR, categories, require

LANES = 6
BURST = LANES * 4
RING = 96
SLOT_BYTES = 32768
SLOT = struct.Struct("<IIQ")     # sequence, size, submission time in ns
FRAME = struct.Struct("<IIB32s") # sequence, size, decision mask, digest
clock = time.perf_counter_ns


def manifest(frame_number, data, values):
    return FRAME.pack(frame_number, len(data), categories(values),
                      sha256(data).digest()) + VECTOR.pack(*values)


def reference_hash(packets):
    h = sha256()
    for i, p in enumerate(packets):
        h.update(FRAME.pack(i, len(p.blob), categories(p.expected), p.digest))
        h.update(VECTOR.pack(*p.expected))
    return h.hexdigest()


def readback(path, packets):
    """Check all bytes, order, outcomes and negative results after the timed write."""
    h = sha256()
    with Path(path).open("rb") as f:
        for i, item in enumerate(packets):
            info = f.read(FRAME.size+VECTOR.size)
            require(info == manifest(i,item.blob,item.expected), "stored output mismatch")
            require(f.read(len(item.blob)) == item.blob, "stored bytes missing or changed")
            h.update(info)
        require(not f.read(1), "trailing stored data")
    return h.hexdigest()


class Sink:
    """Persist the complete binary evidence, or route it entirely in RAM."""
    def __init__(self, path, batch):
        self.batch = batch
        self.fd = None
        self.syncs = self.size = 0
        self.h = sha256()
        if batch:
            self.fd = path.open("xb", buffering=262144)
            folder = os.open(path.parent,os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(folder)
            finally:
                os.close(folder)

    def push(self, number, blob, values):
        info = manifest(number, blob, values)
        self.h.update(info)
        if self.fd:
            self.fd.write(info)
            self.fd.write(blob)
            self.size += len(info) + len(blob)

    def commit(self):
        if self.fd:
            self.fd.flush()
            os.fsync(self.fd.fileno())
            self.syncs += 1

    def close(self):
        if self.fd:
            self.fd.close()


@contextmanager
def output(root, batch):
    if batch:
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp)/"evidence.bin"
            sink = Sink(path, batch)
            try:
                yield sink, path
            finally:
                sink.close()
    else:
        yield Sink(None, 0), None


def finish(root, packets, sink, path, wall, cpu):
    digest = sink.h.hexdigest()
    require(digest == reference_hash(packets), "observer output, order or wire bytes changed")
    if sink.fd:
        require(readback(path, packets) == digest, "readback digest")
    ticks = sum(p.ticks for p in packets)
    rows = sum(p.rows for p in packets)
    size = sum(len(p.blob) for p in packets)
    return dict(starts=len(packets), rows=rows, zero_tick_rows=sum(p.zero_rows for p in packets),
                ticks=ticks, input_bytes=size, observer_cpu_ms=round(cpu/1e6,3), elapsed_ms=round(wall/1e6,3),
                entries_s=round(len(packets)*1e9/wall,2), rows_s=round(rows*1e9/wall,2),
                equivalent_ticks_s=round(ticks*1e9/wall), input_MB_s=round(size*1000/wall,3),
                fsyncs=sink.syncs, stored_bytes=sink.size, verified_digest=digest)


def saturation(root, packets, scanner, batch=0):
    """No feeder or pacing. Every input digest, science projection and decision is consumed."""
    with output(root, batch) as (sink,path):
        start, cpu = clock(), time.process_time_ns()
        for i,p in enumerate(packets):
            sink.push(i, p.blob, scanner(p.blob))
            if batch and ((i+1)%batch == 0 or i+1 == len(packets)):
                sink.commit()
        wall, cpu = clock()-start, time.process_time_ns()-cpu
        return finish(root, packets, sink, path, wall, cpu)


def deadlines(packets, rate, burst=BURST):
    """All producers finish synchronized batches at the requested aggregate tick rate."""
    require(rate > 0 and burst > 0, "positive rate and burst required")
    target = []
    elapsed_ticks = 0
    for i in range(0,len(packets),burst):
        group = packets[i:i+burst]
        elapsed_ticks += sum(p.ticks for p in group)
        target.extend([round(elapsed_ticks*1_000_000_000/rate)] * len(group))
    return target


def feed(packets, target, region, space, ready, pipe):
    """Generate due times independently of consumer progress. Block without dropping data."""
    t0 = clock()+50_000_000
    pipe.send(t0)
    cpu = time.process_time_ns()
    full = waited = 0
    for i,(p,due) in enumerate(zip(packets,target,strict=True)):
        left = t0+due-clock()
        if left > 0:
            time.sleep(left/1e9)
        if not space.acquire(False):
            full += 1
            at = clock()
            if not space.acquire(timeout=60):
                raise TimeoutError("consumer stopped")
            waited += clock()-at
        offset = (i%RING)*SLOT_BYTES
        lo = offset+SLOT.size
        region[lo:lo+len(p.blob)] = p.blob
        SLOT.pack_into(region,offset,i,len(p.blob),clock()-t0)
        ready.release()
    pipe.send(dict(blocked_frames=full, blocked_ms=round(waited/1e6,3),
                   feeder_cpu_ms=round((time.process_time_ns()-cpu)/1e6,3)))
    pipe.close()


def latency(delta):
    values = sorted(delta)
    n = len(values)
    require(n and values[0] >= 0, "measurement clock inversion")
    return {f"p{p}": round(values[ceil(p*n/100)-1]/1e6,3) for p in (50,95,99,100)}


def paced(root, packets, scanner, rate, batch=0, burst=BURST):
    """Measure from intended release to final acceptance, including all queueing and sync waits."""
    target = deadlines(packets, rate, burst)
    require(all(len(p.blob) <= SLOT_BYTES-SLOT.size for p in packets), "oversize packet")
    require(batch in (0,1,burst), "sync must match a burst or a record")
    ctx = mp.get_context("fork")
    space, ready = ctx.BoundedSemaphore(RING), ctx.Semaphore(0)
    receive, send = ctx.Pipe(duplex=False)
    placed, taken, done = [], [], []
    with mmap.mmap(-1,RING*SLOT_BYTES) as mem, output(root,batch) as (sink,path):
        producer = ctx.Process(target=feed,args=(packets,target,mem,space,ready,send))
        producer.start()
        send.close()
        try:
            require(receive.poll(60), "producer failed to start")
            t0 = receive.recv()
            cpu = time.process_time_ns()
            for i in range(len(packets)):
                require(ready.acquire(timeout=60), "producer failed")
                pos = (i%RING)*SLOT_BYTES
                n, size, at = SLOT.unpack_from(mem,pos)
                require(n == i and size <= SLOT_BYTES-SLOT.size, "out-of-order ring slot")
                blob = mem[pos+SLOT.size:pos+SLOT.size+size]
                placed.append(at)
                taken.append(clock()-t0)
                space.release()
                sink.push(i, blob, scanner(blob))
                if not batch or (i+1)%batch == 0 or i+1==len(packets):
                    sink.commit()
                    done.extend([clock()-t0] * (i+1-len(done)))
            cpu = time.process_time_ns()-cpu
            require(receive.poll(60), "missing producer accounting")
            feeding = receive.recv()
            producer.join(60)
            require(producer.exitcode == 0, "producer failed")
        finally:
            receive.close()
            if producer.is_alive():
                producer.kill()
                producer.join()
        result = finish(root, packets, sink, path, done[-1], cpu)
        # Reconstruct the high-water mark immediately before each dequeue and acknowledgement.
        depth = max(bisect_right(placed,t)-i for i,t in enumerate(taken))
        backlog = max(bisect_right(target,t)-i for i,t in enumerate(done))
        require(0 < depth <= RING, "ring depth mismatch")
        result.update(feeding, rate=rate, burst=burst, ring_peak=depth, scheduled_peak=backlog,
                      planned_ms=round(target[-1]/1e6,3), drain_ms=round((done[-1]-target[-1])/1e6,3),
                      outstanding_at_end=len(done)-bisect_right(done,target[-1]),
                      late_to_submit_ms=latency([t-d for t,d in zip(placed,target)]),
                      due_to_ack_ms=latency([t-d for t,d in zip(done,target)]))
        return result
