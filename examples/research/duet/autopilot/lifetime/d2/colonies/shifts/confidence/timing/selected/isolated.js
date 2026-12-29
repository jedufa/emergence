'use strict'
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const {life, gated} = require('../capacity/capacity')
const read = file => fs.readFileSync(path.join(__dirname, file), 'utf8')
function original() {
  const row = read('../first/draws.csv').split('\n').filter(line => line.startsWith('13000136,after,'))
  assert.equal(row.length, 1)
  const code = row[0].split(',')[4]
  const end = read('ledger/population.csv').trimEnd().split('\n').at(-1).split(',')
  assert.equal(end[8], '1')
  assert.equal(code, end[9])
  return Array.from(code, Number)
}
function altered(table, bits) {
  const t = table.slice()
  for (const i of bits) {
    const k = Math.floor(i / 3)
    assert.equal(t[k], 0)
    t[k] ^= 1 << (i % 3)
    assert.equal(t[k], 2)
  }
  return t
}
function simple(reset, b = false) {
  const t = Array(56).fill(0)
  for (let z = 0; z < 4; z++) {
    const weak = z & 2
    const cue = weak ^ (b ? 2 : 0)
    t[z] = 1 << cue
    for (let k = 0; k < 3; k++) {
      const i = 8 + 6*z + 2*k
      t[i] = k === cue ? (z & 1 ? weak : weak ^ 2) : (reset && k === 1 ? weak : z)
      t[i+1] = k === cue ? weak+1 : t[i]
    }
  }
  return t
}
function run() {
  const t = original()
  const policies = {
    original: t, placement: altered(t,[67]), order: altered(t,[100]), both: altered(t,[67,100]),
    strength: simple(false), gap_reset: simple(true)
  }
  const lines = ['share,policy,survival,net,expected_ticks']
  for (let j = 0; j <= 20; j++) {
    const rate = j/20
    const summary = {}
    for (const [label, policy] of Object.entries(policies)) {
      const end = life(policy, gated(rate)).at(-1)
      if (['strength','gap_reset'].includes(label) && [0,4,20].includes(j)) {
        const flipped = life(simple(label === 'gap_reset',true), gated(rate)).at(-1)
        assert.ok(Math.abs(flipped.alive-end.alive)<1e-10 && Math.abs(flipped.net-end.net)<1e-8)
      }
      summary[label] = [end.alive,end.net]
      lines.push([rate,label,...[end.alive,end.net,end.ticks].map(n => n.toFixed(9))].join(','))
    }
    if ([0,4,20].includes(j)) console.log(rate,JSON.stringify(summary))
  }
  return lines.join('\n')+'\n'
}
if (require.main === module) {
  const raw = run()
  if (process.argv[2] === '--write') fs.writeFileSync(path.join(__dirname,'isolated.csv'),raw)
  else assert.equal(read('isolated.csv'),raw)
}
