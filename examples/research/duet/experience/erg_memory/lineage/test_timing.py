from random import Random
import unittest

if __package__:
    from . import timing as t
else:
    import timing as t


class Totals(unittest.TestCase):
    def test_subtraction_and_redundant_controls(self):
        random = Random(379)
        for _ in range(10):
            terms={k:random.randrange(10**8,2*10**8) for k in t.RULES}
            arms={t.RULES[k]:v for k,v in terms.items()}
            values={k:sum(arms[a] for a in row) for k,row in t.DESIGNS.items()}
            self.assertEqual(t.solve({k:values[k] for k in t.PRIMARY}),terms)
            self.assertEqual(t.solve(values),terms)
            for name in ('exception','rc_links','wc_links'):
                with self.assertRaisesRegex(ValueError,'contradictory'):
                    t.solve({**values,name:values[name]+1})
            with self.assertRaisesRegex(ValueError,'noninteger'):
                t.solve({**values,'fresh_marks':values['fresh_marks']+1})
            del values['rf_links']
            with self.assertRaisesRegex(ValueError,'unobserved'):
                t.solve(values)

    def test_interruption(self):
        data=t.a.v.verify()
        t.interruption(data)
        data['fresh_marks'][1]['plan_sha256']='a'*64
        with self.assertRaisesRegex(ValueError,'changed plan'):
            t.interruption(data)

    def test_saved(self):
        path=t.HERE/'duration.json'
        if not path.exists():
            self.skipTest('pending two independent fresh contrasts')
        data=t.a.v.verify()
        frozen={k:v for k,v in data.items() if k in t.PRIMARY or v[0]['founders']!=8192}
        self.assertEqual(t.recover(frozen),t.a.v.read(path))
        observed=t.recover(data)
        self.assertEqual(observed['arms'],t.a.v.read(path)['arms'])
        full=t.HERE/'expanded.json'
        if full.exists():
            self.assertEqual(observed,t.a.v.read(full))


if __name__=='__main__':
    unittest.main()
