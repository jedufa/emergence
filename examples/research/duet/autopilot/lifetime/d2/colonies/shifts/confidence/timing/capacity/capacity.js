'use strict'
// Finite-life D2 capacity comparison. This code never writes to the original tables.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const source = path.resolve(__dirname, '../../richer/delay_audit')
const lengths = [0, 1, 2, 3, 4, 5]
const chance = d => d === 0 ? 0.8 : 0.04

// f is the share of scheduled switches falling after at least one blank.
function gated(f) {
  assert.ok(f >= 0 && f <= 1)
  return lengths.map(d => d ? f * 5 / 32 : (1 - f) * 5 / 128)
}
const schedules = {
  direct: gated(0), flat: gated(0.2), gaps: gated(1),
  short: lengths.map(d => d === 1 || d === 2 ? 25 / 64 : 0),
  long: lengths.map(d => d >= 4 ? 25 / 64 : 0)
}
const resetAt = {keep: [], reset: [1, 2, 3, 4], short: [1, 2], long: [4]}
const take = (table, z, k) => (table[z] >> k) & 1
const next = (table, z, k, win = false) => table[8 + 6*z + 2*k + Number(win)]

function reachable(table) {
  assert.equal(table.length, 56)
  assert.ok(table.every(x => Number.isInteger(x) && x >= 0 && x < 8))
  assert.ok(table.slice(0, 8).every(x => x !== 2 && x !== 5))
  const seen = new Set([0])
  for (const z of seen) {
    assert.ok(table[z] === 1 || table[z] === 4)
    for (const k of [0, 1, 2]) {
      seen.add(next(table, z, k))
      if (take(table, z, k)) seen.add(next(table, z, k, true))
    }
  }
  return seen
}

function family(code, strong) {
  const x = Array.from(code, Number)
  const used = reachable(x)
  assert.ok(used.has(strong) && strong !== 0)
  assert.equal(next(x, 0, 1), 0)
  assert.ok([0, strong].includes(next(x, strong, 1)))
  const spare = Array.from({length: 8}, (_, i) => i).filter(i => !used.has(i))
  assert.equal(spare.length, 4)
  const policies = {}
  for (const [label, clear] of Object.entries(resetAt)) {
    const y = x.slice()
    y[10 + 6*strong] = spare[0]
    for (const [j, dst] of spare.entries()) {
      const row = clear.includes(j + 1) ? 0 : strong
      y[dst] = x[row]
      for (let k = 0; k < 6; k++) y[8 + 6*dst + k] = x[8 + 6*row + k]
      y[10 + 6*dst] = spare[Math.min(j + 1, 3)]
    }
    assert.equal(reachable(y).size, 8)
    policies[label] = y
  }
  return {spare, policies}
}

// Start each iteration immediately before a signed offer. The current hidden sign
// already includes the switch, if any, since the preceding offer. Initial sign fair.
// All reachable rows eat one signed cue and refuse the other cue and every blank.
function life(table, risk, offers = 192, start = 64) {
  assert.ok(offers > 0 && start > 0 && Number.isInteger(offers) && Number.isInteger(start))
  assert.ok(risk.length === 6 && risk.every(q => q >= 0 && q <= 1))
  const stride = start + offers*9 + 1
  const living = new Float64Array(16*stride)
  const fed = new Float64Array(16*stride)
  living[0 + start] = living[stride + start] = 0.5
  const rows = [...reachable(table)]
  let deaths = 0, overshoot = 0, net = 0, ticks = 0
  const trace = []
  for (let age = 1; age <= offers; age++) {
    const upper = start + 9*(age - 1)
    fed.fill(0)
    for (const z of rows) {
      const eaten = table[z] === 1 ? 0 : 2
      const gain = next(table, z, eaten, true)
      const loss = next(table, z, eaten)
      const rest = next(table, z, 2 - eaten)
      for (const sign of [0, 1]) {
        const src = (2*z + sign)*stride
        const rate = eaten === 2*sign ? 7/8 : 1/8
        const a = (2*gain + sign)*stride
        const b = (2*loss + sign)*stride
        const c = (2*rest + sign)*stride
        let here = 0
        for (let e = 1; e <= upper; e++) {
          const p = living[src + e]*0.5
          if (!p) continue
          here += p
          fed[a + e + 9] += p*rate
          if (e > 10) fed[b + e - 10] += p*(1 - rate)
          else {
            deaths += p*(1 - rate)
            overshoot += p*(1 - rate)*(10 - e)
          }
          if (e > 1) fed[c + e - 1] += p
          else deaths += p
        }
        ticks += 2*here
        net += here*(9*rate - 10*(1 - rate) - 1)
      }
    }
    let alive = 0, balance = 0
    for (let i = 0; i < fed.length; i++) {
      const mass = fed[i]
      if (!mass) continue
      alive += mass
      balance += mass*(i % stride)
    }
    assert.ok(Math.abs(alive + deaths - 1) < 1e-9)
    assert.ok(Math.abs(balance - overshoot - start - net) < 1e-8)
    trace.push({alive, net, ticks})
    if (age === offers) break
    living.fill(0)
    for (const z of rows) {
      let dst = z
      for (const d of lengths) {
        if (d) dst = next(table, dst, 1)
        const prob = chance(d), keep = prob*(1 - risk[d]), flip = prob*risk[d]
        for (const sign of [0, 1]) {
          const src = (2*z + sign)*stride
          const a = (2*dst + sign)*stride - d
          const b = (2*dst + 1 - sign)*stride - d
          let time = 0
          for (let e = 1; e <= d; e++) {
            const dead = fed[src + e]*prob
            deaths += dead
            time += e*dead
          }
          let mass = 0
          for (let e = d + 1; e <= upper + 9; e++) {
            const p = fed[src + e]
            if (!p) continue
            mass += p
            living[a + e] += keep*p
            living[b + e] += flip*p
          }
          time += d*mass*prob
          net -= time
          ticks += time
        }
      }
    }
  }
  return trace
}

// All observations are voluntary. A path that would require forcing a gather is
// reported as unreachable. The posterior is an external observer's calculation.
function probe(table, risk, placement, length, history) {
  assert.ok(lengths.includes(length))
  assert.ok(['late', 'early'].includes(placement))
  assert.ok(['strong', 'weak'].includes(history))
  const blank = '_'.repeat(length)
  const first = history === 'strong' ? 'GGL' : 'GGG'
  const last = history === 'strong' ? 'GG' : 'LG'
  const path = placement === 'late' ? first + '....' + last + blank : first + blank + last
  let z = 0, p = 0.5, energy = 64, gap = 0
  for (const x of path + 'L') {
    const cue = x === '_' ? 1 : x === '.' ? 2 : 0
    const eat = x === 'G' || x === 'L'
    if (Boolean(take(table, z, cue)) !== eat) return null
    if (cue === 1) gap++
    else {
      p = risk[gap] + (1 - 2*risk[gap])*p
      gap = 0
      if (x === 'G') p = 7*p/(1 + 6*p)
      if (x === 'L') p = p/(7 - 6*p)
    }
    z = next(table, z, cue, x === 'G')
    energy += eat ? (x === 'G' ? 9 : -10) : -1
    assert.ok(energy > 0)
  }
  const belief = risk[0] + (1 - 2*risk[0])*p
  return {age: path.length + 1, energy, choice: take(table, z, 0) ? 'A' : 'B',
    probability: 1/8 + (3/4)*belief}
}

const num = x => Number.isInteger(x) ? x : Number(x.toFixed(9))
const csv = rows => rows.map(row => row.map(x => typeof x === 'number' ? num(x) : x)
  .join(',')).join('\n') + '\n'

function calculate(inputs) {
  const tables = [['pool', 'policy', 'code']]
  const outcomes = [['pool', 'risk', 'policy', 'mean_net', 'alive', 'mean_ticks']]
  const curves = [['pool', 'risk', 'offer', 'net_difference', 'survival_difference_pp']]
  const allocation = [['pool', 'gap_switch_share', 'risk_no_gap', 'risk_gap',
                       'net_difference', 'survival_difference_pp']]
  const probes = [['placement', 'gap', 'history', 'age', 'energy',
    ...Object.keys(schedules).map(x => 'prob_' + x), ...Object.keys(resetAt)]]
  const all = []
  for (const [i, pool] of inputs.pool.entries()) {
    const {policies} = family(inputs.codes[i], inputs.strong[i])
    all.push(policies)
    for (const [name, table] of Object.entries(policies)) tables.push([pool, name, table.join('')])
    const main = {}
    for (const [name, risk] of Object.entries(schedules)) {
      const traces = {}
      for (const [policy, table] of Object.entries(policies)) {
        const path = life(table, risk)
        traces[policy] = path
        const tail = path.at(-1)
        outcomes.push([pool, name, policy, tail.net, tail.alive, tail.ticks])
      }
      main[name] = traces
      if (['direct', 'flat', 'gaps'].includes(name)) {
        for (const [j, k] of traces.keep.entries()) {
          const r = traces.reset[j]
          curves.push([pool, name, j + 1, k.net - r.net, 100*(k.alive - r.alive)])
        }
      }
    }
    for (let j = 0; j <= 20; j++) {
      const risk = gated(j/20)
      const cache = {0: 'direct', 4: 'flat', 20: 'gaps'}[j]
      const last = policy => (cache ? main[cache][policy] : life(policies[policy], risk)).at(-1)
      const k = last('keep'), r = last('reset')
      allocation.push([pool, j/20, risk[0], risk[1], k.net - r.net, 100*(k.alive - r.alive)])
    }
  }
  for (const when of ['late', 'early']) for (const d of lengths) {
    for (const history of ['strong', 'weak']) {
      const predictions = new Map(), actions = new Map()
      const time = new Set(), balance = new Set()
      for (const group of all) for (const [policy, table] of Object.entries(group)) {
        for (const [name, risk] of Object.entries(schedules)) {
          const row = probe(table, risk, when, d, history)
          const choice = row ? row.choice : 'unreachable'
          if (actions.has(policy)) assert.equal(actions.get(policy), choice)
          actions.set(policy, choice)
          if (!row) continue
          time.add(row.age)
          balance.add(row.energy)
          if (predictions.has(name)) assert.equal(predictions.get(name), row.probability)
          predictions.set(name, row.probability)
        }
      }
      assert.equal(predictions.size, 5)
      assert.equal(time.size, 1)
      assert.equal(balance.size, 1)
      probes.push([when, d, history, ...time, ...balance, ...predictions.values(), ...actions.values()])
    }
  }
  return {'tables.csv': csv(tables), 'outcomes.csv': csv(outcomes),
    'curves.csv': csv(curves), 'allocation.csv': csv(allocation), 'setback.csv': csv(probes)}
}

module.exports = {source, schedules, gated, chance, lengths, family, life, probe, calculate}
if (require.main === module) {
  const args = process.argv.slice(2)
  const write = args[0] === '--write'
  if (write) args.shift()
  assert.ok(args.length <= 1)
  const inputs = JSON.parse(fs.readFileSync(path.join(args[0] || source, 'inputs.json')))
  for (const [name, content] of Object.entries(calculate(inputs))) {
    const dest = path.join(__dirname, name)
    if (write) fs.writeFileSync(dest, content)
    else assert.equal(fs.readFileSync(dest, 'utf8') === content, true, name + ' differs')
    console.log(name, content.trimEnd().split('\n').length - 1)
  }
}
