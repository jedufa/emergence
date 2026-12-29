'use strict'
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const {source, schedules, gated, chance, lengths, family, life, probe} = require('./capacity')
const data = process.argv[2] || source
const read = file => JSON.parse(fs.readFileSync(path.join(data, file)))
const inputs = read('inputs.json')
const checks = read('checks.json')
const near = (x, y, tol = 1e-9) => assert.ok(Math.abs(x - y) < tol, x + ' != ' + y)

// Check equality on every possible path by traversing all reachable row pairs.
// The blank has no possible positive outcome.
function equivalent(a, b) {
  const todo = new Set([0])
  for (const pair of todo) {
    const i = pair >> 3, j = pair & 7
    if (a[i] !== b[j]) return false
    for (let k = 0; k < 3; k++) {
      const both = k !== 1 && (a[i] & (1 << k))
      for (let v = 0; v <= (both ? 1 : 0); v++) {
        const u = 8 + 2*k + v
        todo.add(a[u + 6*i]*8 + b[u + 6*j])
      }
    }
  }
  return true
}

// Independent, tiny exhaustive tree. Enumerate even the unobserved payment of
// each declined meal. Stop at death, also when the last unit is spent waiting.
function tiny(code, risk, horizon, start) {
  let alive = 0, net = 0, ticks = 0
  function walk(left, state, sign, e, t, w) {
    if (!w) return
    if (left === 0 || e <= 0) {
      alive += w*Number(e > 0)
      net += w*(e - start)
      ticks += w*t
      return
    }
    for (const wait of (left === horizon ? [0] : [0, 1, 2, 3, 4, 5])) {
      const prob = w*(left === horizon ? 1 : (wait === 0 ? 20/25 : 1/25))
      if (e <= wait) {
        walk(0, state, sign, 0, t + e, prob)
        continue
      }
      let z = state
      for (let j = 0; j < wait; j++) z = code[z*6 + 10]
      for (const flip of [0, 1]) for (const cue of [0, 1]) for (const error of [0, 1]) {
        const now = sign ^ flip
        const eat = Boolean(code[z] & (cue ? 4 : 1))
        const win = eat && (now ^ error) === cue
        const mass = prob*(flip ? risk[wait] : 1 - risk[wait])*(error ? 1/16 : 7/16)
        const dest = code[8 + 6*z + cue*4 + Number(win)]
        const change = eat ? (win ? 9 : -10) : -1
        walk(left - 1, dest, now, e - wait + change, t + wait + 1, mass)
      }
    }
  }
  walk(horizon, 0, 0, start, 0, 0.5)
  walk(horizon, 0, 1, start, 0, 0.5)
  return {alive, net, ticks}
}

assert.deepEqual(inputs.pool, [12000095, 12100096])
assert.deepEqual(inputs.strong, [2, 6])
assert.deepEqual(schedules.flat, Array(6).fill(1/32))
for (const law of [...Object.values(schedules), ...Array.from({length: 21}, (_, i) => gated(i/20))]) {
  near(law.reduce((s, q, d) => s + chance(d)*q, 0), 1/32, 1e-14)
}
assert.throws(() => gated(1.01))
assert.throws(() => family('0123', 1))

for (const [i, code] of inputs.codes.entries()) {
  const strong = inputs.strong[i]
  const {policies, spare} = family(code, strong)
  assert.deepEqual(spare, i === 0 ? [1, 5, 6, 7] : [2, 4, 5, 7])
  const base = checks.core.find(x => x.i === i && x.blank === 0 && !Object.keys(x.opts).length)
  for (const [label, t] of Object.entries(policies)) {
    for (const [other, v] of Object.entries(policies)) assert.equal(equivalent(t, v), label === other)
    if (label === 'keep' || label === 'reset') {
      const plain = Array.from(code, Number)
      plain[10 + 6*strong] = label === 'keep' ? strong : 0
      assert.equal(equivalent(t, plain), true)
      const result = life(t, schedules.flat).at(-1)
      near(result.net, base[label].net)
      near(result.alive, base[label].alive)
    }
    for (const law of Object.values(schedules)) for (const energy of [1, 10, 64]) {
      const got = life(t, law, 3, energy).at(-1)
      const expected = tiny(t, law, 3, energy)
      for (const k of Object.keys(expected)) near(got[k], expected[k])
    }
    for (const d of lengths) {
      const keep = label === 'keep' || !d ||
        (label === 'short' && d >= 3) || (label === 'long' && d < 4)
      const a = probe(t, schedules.flat, 'late', d, 'strong')
      const b = probe(t, schedules.flat, 'late', d, 'weak')
      assert.deepEqual([a.age, b.age, a.energy, b.energy], [10 + d, 10 + d, 76 - d, 76 - d])
      assert.equal(a.choice, keep ? 'A' : 'B')
      assert.equal(b.choice, 'B')
      near(a.probability, 0.675992573)
      near(b.probability, 0.443638698)
      const r = probe(t, schedules.gaps, 'early', d, 'weak')
      assert.equal(Boolean(r), Boolean(keep))
      for (const name of ['gaps', 'short', 'long']) {
        const law = schedules[name]
        const strong = probe(t, law, 'late', d, 'strong')
        const weak = probe(t, law, 'late', d, 'weak')
        near(strong.probability, weak.probability)
        if (!law[d]) near(weak.probability, 0.86)
        else {
          near(weak.probability, name === 'gaps' ? 0.448835042 : 0.261383989)
          assert.ok(probe(t, law, 'early', d, 'strong').probability > 0.8)
        }
      }
    }
  }
}
console.log('Passed risk, construction, exhaustive equivalence, 120 short trees, legacy comparison and setback checks')
