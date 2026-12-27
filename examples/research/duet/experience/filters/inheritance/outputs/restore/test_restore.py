"""Small tests of branch order, profile matches and inactive endpoints."""
import unittest
from examples.research.duet.experience.filters.inheritance.outputs.restore import verify as v


class Withdrawal(unittest.TestCase):
    def test_same_size_distinct_states(self):
        branches=[dict(branch=k,live=n,sha256=s) for k,n,s in
                  zip(v.MODES,[0,512,512,0],["","a","b",""])]
        r=v.summary(3,branches,[[1],[2],[2],[3]])
        self.assertEqual((r["pattern"],r["focal_pattern"]),("0110",1))
        self.assertEqual((r["kept_history"],r["restored_history"]),(1,0))
        self.assertEqual((r["kept_frame"],r["restored_frame"]),(0,0))

    def test_other_patterns(self):
        for i in range(16):
            bits=f"{i:04b}"
            branches=[dict(branch=k,live=int(n),sha256="same" if int(n) else "")
                      for k,n in zip(v.MODES,bits)]
            r=v.summary(1,branches,[[],[],[],[]])
            self.assertEqual(r["focal_pattern"],int(bits=="0110"))
            self.assertEqual(r["kept_frame"],int(bits[1:3]=="11"))
            self.assertEqual(r["restored_frame"],int(bits[::3]=="11"))
