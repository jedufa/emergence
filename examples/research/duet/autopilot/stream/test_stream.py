"""Public synthetic tests. The benchmark uses only the independent survey files."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from .bench import (BURST, RING, SLOT_BYTES, deadlines, latency, manifest, paced,
                    readback, reference_hash, saturation)
from .measure import cases, enough
from .reader import HERE, Native, python_reader
from .wire import META, NATIVE, Packet, categories


def sample(live=True, reverse=False):
    """Emit complete test records in the fixed shape. These are never benchmark inputs."""
    seed = 13579 + int(live) + int(reverse)
    data = []
    def window(part, mode, start, ticks, end):
        phase = {-1:"source", 0:"hard", 8:"third"}[mode]
        z = {name:0 for name in NATIVE}
        z.update(field=seed, seed=seed, mode=mode, start=start, duration=2400,
                 part=part, arm="pool128", phase=phase, active=end, ticks=ticks,
                 decisions=256*ticks, checked=256*ticks, ua=2**64-1,
                 probes=int(ticks>0)*4, avoids=int(ticks>0), favors=2*int(ticks>0))
        data.append(",".join(str(z[name]) for name in NATIVE))
    at = 0
    for part in range(1,25):
        amount = 2400 if live else 9 if part==1 else 0
        window(part,-1,at,amount,256 if live else 0)
        at += amount
    values = [256,100,0,0,100,0,0,0,100,0,0] if live else [0]*11
    data.extend([",".join(["CENSUS", *map(str,values)]), "READY" if live else "EXTINCT"])
    if live:
        for mode in (0,8):
            success = bool(mode)==reverse
            at = 57600
            for part in range(1,5):
                amount = 3600 if success else 12 if part==1 else 0
                window(part,mode,at,amount,256 if success else 0)
                at += amount
    blob = META.pack(seed,b"x"*32,b"y"*32 if live else bytes(32)) + ("\n".join(data)+"\n").encode()
    projection = python_reader(blob)
    return Packet(seed,live,projection[16]+projection[23],projection[-2],projection[-1],
                  blob,sha256(blob).digest(),projection)


class TestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(cls.work.cleanup)
        cls.native = Native(cls.work.name)

    def test_science_and_failures(self):
        for live,reverse,mask in ((True,False,8),(True,True,2+4+16),(False,False,1)):
            p = sample(live, reverse)
            self.assertEqual(self.native(p.blob), p.expected)
            self.assertEqual(categories(p.expected),mask)
            self.assertEqual(p.rows,32 if live else 24)
            self.assertEqual(p.zero_rows,3 if live else 23)

    def test_truncation_and_wrong_identity(self):
        blob = sample().blob
        prefix, body = blob[:META.size], blob[META.size:]
        rows = body.splitlines(keepends=True)
        for broken in (body[:-10],b"".join(rows[1:]),body+rows[-1],
                       body.replace(b"pool128",b"pool129",1),
                       body.replace(b",hard,",b",third,",1),
                       body.replace(b"source,1,",b"source,2,",1),
                       body.replace(b"CENSUS,256,",b"CENSUS,1,",1),
                       body.replace(b"READY",b"EXTINCT",1)):
            self.assertNotEqual(broken,body)
            for fn in (self.native,python_reader):
                with self.assertRaises((ValueError,TypeError)):
                    fn(prefix+broken)

    def test_untouched_field_protected_by_hash(self):
        p = sample(False)
        altered = p.blob.replace(str(2**64-1).encode(),str(2**64-2).encode(),1)
        self.assertEqual(self.native(altered),p.expected)
        self.assertNotEqual(manifest(0,altered,p.expected),manifest(0,p.blob,p.expected))

    def test_ring_wrap_and_final_partial_sync(self):
        inputs = [sample(False),sample(True),sample(True,True)] * (RING//3+3)
        result = paced(self.work.name,inputs,self.native,1_000_000_000,BURST)
        self.assertEqual(result["verified_digest"],reference_hash(inputs))
        self.assertEqual(result["starts"],len(inputs))
        self.assertEqual(result["fsyncs"],(len(inputs)+BURST-1)//BURST)
        self.assertLessEqual(result["ring_peak"],RING)
        self.assertEqual(result["zero_tick_rows"],sum(p.zero_rows for p in inputs))

    def test_common_completion_schedule(self):
        stream = [sample(),sample(False),sample()]
        three = deadlines(stream,3_000_000,burst=2)
        self.assertEqual(three[0],three[1])
        self.assertLess(three[1],three[2])
        self.assertEqual(three[-1],round(sum(p.ticks for p in stream)*1e9/3_000_000))
        self.assertEqual(deadlines(stream,3_000_000,burst=1)[-1],three[-1])

    def test_durable_evidence(self):
        p,q=sample(),sample(False)
        output=Path(self.work.name)/"test.bin"
        output.write_bytes(manifest(0,p.blob,p.expected)+p.blob)
        self.assertEqual(readback(output,[p]),reference_hash([p]))
        with self.assertRaises(ValueError):
            readback(output,[q])
        with self.assertRaises(ValueError):
            readback(output,[p,q])
        output.write_bytes(output.read_bytes()+b"junk")
        with self.assertRaises(ValueError):
            readback(output,[p])
        output.unlink()
        for sync in (0,1,BURST):
            stats = saturation(self.work.name, [p,q], self.native, sync)
            self.assertEqual(stats["fsyncs"], {0:0,1:2,BURST:1}[sync])
            self.assertEqual(stats["verified_digest"],reference_hash([p,q]))

    def test_invalid_or_unprocessed_rows(self):
        p = sample()
        with self.assertRaises(ValueError):
            saturation(self.work.name,[p],lambda b:(0,)*27)
        huge = Packet(p.seed,p.entered,p.ticks,p.rows,p.zero_rows,b"x"*SLOT_BYTES,p.digest,p.expected)
        with self.assertRaises(ValueError):
            paced(self.work.name,[huge],self.native,3_000_000)

    def test_summary_rules(self):
        self.assertEqual(len(set(cases())),117)
        self.assertEqual(latency([0,5_000_000,10_000_000])["p50"],5)
        metrics=dict(blocked_frames=0,drain_ms=50,due_to_ack_ms={"p99":100})
        self.assertTrue(enough(metrics))
        self.assertFalse(enough(dict(metrics,blocked_frames=1)))
        self.assertFalse(enough(dict(metrics,drain_ms=101)))
        self.assertFalse(enough(dict(metrics,due_to_ack_ms={"p99":101})))


if __name__=="__main__":
    unittest.main()
