import test from 'node:test'
import assert from 'node:assert/strict'
import {transform} from '../src/cursor.ts'

test('negative x and oblique physical axes round trip',()=>{
  const a=[[-2,0,0,12],[0,0.6,-0.8,1],[0,0.8,0.6,2],[0,0,0,1]]
  const mm=transform(a,[2,4,8])
  assert.equal(mm[0],8)
  const voxel=transform(a,mm,true)
  assert.deepEqual(voxel.map(Math.round),[2,4,8])
})
