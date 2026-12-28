"""Offline cross-checks for the crossed harvest probes. No simulations."""
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.delay.matched.readings import audit, cells, instrument, run


class StructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parents = run.cases()

    def test_select_all_entrants_in_order(self):
        with (run.previous.DATA/"main.csv").open() as f:
            expected = [int(r["seed"]) for r in csv.DictReader(f) if
                        (r["sensor"],r["arm"],r["ticks"])==("intake","delay","57600") and int(r["active"])]
        self.assertEqual(len(expected), 27)
        self.assertEqual([r["seed"] for r in self.parents], [*expected,1647796272])
        self.assertEqual(len({r[k] for r in self.parents for k in ("seed","field")}), 56)

    def test_grid_and_parent_prefix(self):
        self.assertEqual(set(instrument.BRANCHES), {(f,t,h) for f in (0,1) for t in (0,1) for h in (0,2,3,4)})
        self.assertEqual(len(instrument.BRANCHES), 16)
        self.assertEqual([audit.LEGACY[b] for b in instrument.BRANCHES[:5]], list(run.a.BRANCHES))
        self.assertRaisesRegex(ValueError, "outside", audit.verify, audit.DATA, True)
        self.assertRaisesRegex(ValueError, "workers", run.run, audit.DATA, 5)

    def test_counterfactual_without_changed_scores(self):
        r = dict(active=1,ticks=14400,decisions=20000,births=2,paid=1,exposure=16,extra=5,altered=0,
                 state_sha256="a"*64,memory_sha256="b"*64)
        audit.validate(r, {"active":2}, (1,1,3), r)
        for k, v in (("active",4),("ticks",14399),("altered",20001),("paid",22),("extra",-1),
                     ("memory_sha256",audit.EMPTY),("state_sha256","c"*64)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                audit.validate({**r,k:v}, {"active":2}, (1,1,3), r)

    def test_branch_population_limits(self):
        r = dict(active=5,ticks=14400,decisions=14402,births=2,paid=1,exposure=16,extra=5,altered=1,
                 state_sha256="a"*64,memory_sha256="b"*64)
        audit.validate(r, {"active":3}, (0,1,3), None)
        for k, v in (("active",6),("decisions",14401)):
            with self.assertRaisesRegex(ValueError, "branch population"):
                audit.validate({**r,k:v}, {"active":3}, (0,1,3), None)

    def test_losses_and_rescues_use_matching_timing(self):
        rows = []
        # Two fictional histories. Switch fields or gain both when flat.
        for seed in (1,2):
            for field in (seed,seed+20):
                for flat in (0,1):
                    for cut in (0,2,3,4):
                        original = field==seed
                        alive = (original if seed==1 else not original) if flat else True
                        if flat and cut==3:
                            alive = not original if seed==1 else True
                        rows.append(dict(source="matched",seed=seed,field=field,flat=flat,replace=cut,active=int(alive)))
        results = audit.summarize(audit.pair(rows))["outcomes"]
        self.assertEqual(results["flat_3"]["original"], dict(survived=1,lost=1,rescued=1))
        self.assertEqual(results["flat_3"]["alternate"], dict(survived=2,lost=0,rescued=1))
        self.assertEqual(results["flat_3"]["both"], dict(survived=1,lost=0,rescued=1))
        self.assertEqual(results["usual_3"]["both"], dict(survived=2,lost=0,rescued=0))


class CellTests(unittest.TestCase):
    @staticmethod
    def fixture(intake, enabled):
        # A two-row controller. Energy has two extra ticks, harvest has
        # coefficient -1 and the internal link has one extra tick.
        state = bytearray(cells.STATE_BYTES)
        struct.pack_into("<Q", state, 8, 29)
        struct.pack_into("<QQ", state, 16, 263,1)
        struct.pack_into("<QQ", state, 120, 6,261)
        struct.pack_into("<h", state, 24768+4, 1)
        struct.pack_into("<H", state, 26816+4, 5)
        struct.pack_into("<Q", state, 31936, 4)
        struct.pack_into("<Q", state, 32000+2*8, 257)
        genes = bytearray(22)
        genes[0],genes[1],genes[19] = 1,255,1
        state += struct.pack("<i",2)+genes+struct.pack("<5i",0,0,0,0,0)
        expected = {(True,True):(3,10,11), (True,False):(-3,5,5),
                    (False,True):(7,11,9), (False,False):(1,3,3)}
        x, y, queued = expected[intake,enabled]
        state += struct.pack("<12i",x,y,5,1,3,7,9,11,100,4,103,-2)
        memory = bytearray(struct.pack("<Qi",257,5))
        for energy, harvest in ((1,4),(3,-2),(7,1),(9,2),(11,-3)):
            memory += struct.pack("<ii",energy,harvest if intake else 0)
        clocks = bytearray(180)
        clocks[0],clocks[19] = 2,1
        queues = [1,3]+[0]*178
        queues[38] = queued
        return state, memory+clocks+struct.pack("<180i", *queues)

    def test_signed_and_energy_with_and_without_timing(self):
        for intake in (True,False):
            for enabled in (True,False):
                state, memory = self.fixture(intake,enabled)
                self.assertEqual(cells.verify(state,memory,tick=29,active=1,births=6,
                                              intake=intake,enabled=enabled), 2)
                self.assertEqual(cells.split(memory*2,[0,1,0,1]), [b"",memory,b"",memory])

    def test_newborn_and_saturated_native_age(self):
        for age in (0,65537):
            state = bytearray(cells.STATE_BYTES)
            struct.pack_into("<QQQ", state, 8, age+1,258,1)
            struct.pack_into("<QQ", state, 120, 1,256)
            struct.pack_into("<h", state, 24768, 42 if age else 30)
            struct.pack_into("<H", state, 26816, 65535 if age else 0)
            struct.pack_into("<Q", state, 31936, 1)
            struct.pack_into("<Q", state, 32000, 257)
            state += struct.pack("<7i",0,0,0,0,0,0,age)
            if age:
                state += struct.pack("<10i",42,42,42,42,42,42,0,-1,0,-1)
            memory = struct.pack("<Qi",257,age)+struct.pack("<ii",42,-1)*min(18,age)+bytes(900)
            self.assertEqual(cells.verify(state,memory,tick=age+1,active=1,births=1),0)
            state[26816 if age else 24768] ^= 1
            self.assertRaises(ValueError, cells.verify, state, memory, tick=age+1, active=1, births=1)

    def test_six_row_chain_reads_eighteen_steps(self):
        strand = bytearray(90)
        clock = bytearray(90)
        sites = (1,19,33,49,67,87)
        for k in sites:
            strand[k], clock[k] = 1,2
        history = [(0,k) for k in range(1,19)]
        for enabled in (True,False):
            hidden, queues = cells.reconstruct((strand,b""), (clock,bytes(90)), history, True, enabled)
            stride = 3 if enabled else 1
            self.assertEqual(hidden, tuple(stride*i for i in range(1,7)))
            for i,k in enumerate(sites):
                self.assertEqual(queues[2*k:2*k+2], (i*stride+1,i*stride+2))

    def test_reject_live_state_or_queue_corruption(self):
        state, memory = self.fixture(True,True)
        for data, idx in ((state,8),(state,16),(state,128),(state,24772),(state,26820),(state,-48),(memory,0),(memory,-720),(memory,-720+38*4)):
            with self.subTest(offset=idx):
                data[idx] ^= 1
                self.assertRaises(ValueError, cells.verify, state, memory, tick=29, active=1, births=6)
                data[idx] ^= 1
        self.assertRaises(ValueError, cells.split, memory[:-1], [1])
        self.assertRaises(ValueError, cells.split, memory, [0])


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = audit.verify()
        cls.parents = run.cases()
        cls.rows = audit.read(audit.DATA/"main.csv", cls.parents)

    def test_independent_survival_sets(self):
        all_matched = {r["seed"] for r in self.parents[:-1]}
        focal = set(run.FOCAL)
        for name, members in (("matched",all_matched), ("focal",focal), ("earlier",{1647796272})):
            self.assertEqual(self.summary[name]["cases"], len(members))
            for flat in (0,1):
                for position in (0,2,3,4):
                    label = ("flat_" if flat else "usual_")+str(position)
                    observed = self.summary[name]["outcomes"][label]

                    def surviving(cut):
                        seeds = [set(),set()]
                        for r in self.rows:
                            if r["seed"] in members and (r["replace"],r["flat"])==(cut,flat) and r["active"]:
                                seeds[r["field"]!=r["seed"]].add(r["seed"])
                        return (*seeds, seeds[0]&seeds[1])

                    for k, was, now in zip(("original","alternate","both"), surviving(0), surviving(position), strict=True):
                        self.assertEqual(observed[k], dict(survived=len(now),lost=len(was-now),rescued=len(now-was)))

    def test_incomplete_or_reordered_evidence(self):
        rows = self.rows[:16]
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"one.csv"
            path.write_bytes(run.table(rows))
            self.assertEqual(audit.read(path, self.parents[:1]), rows)
            bad = [{**rows[0],"state_sha256":sha256(b"changed").hexdigest()}, *rows[1:]]
            for variant in (rows[:-1], list(reversed(rows)), [*rows,rows[0]], bad):
                path.write_bytes(run.table(variant))
                self.assertRaises(ValueError, audit.read, path, self.parents[:1])

    def test_disagreeing_build_or_summary(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)/"copy"
            shutil.copytree(audit.DATA, root)
            for name in ("source-main.csv", "alt.csv", "pairs.csv", "summary.json"):
                with self.subTest(name=name):
                    path = root/name
                    data = path.read_bytes()
                    path.write_bytes(data+b"\n")
                    self.assertRaises(ValueError, audit.verify, root)
                    path.write_bytes(data)


if __name__ == "__main__":
    unittest.main()
