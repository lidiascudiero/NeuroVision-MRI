import {test} from "node:test"
import assert from "node:assert/strict"
import {readFileSync,statSync} from "node:fs"
import {join,dirname} from "node:path"
import {fileURLToPath} from "node:url"
import {gunzipSync} from "node:zlib"

const root=join(dirname(fileURLToPath(import.meta.url)),"../explorer/public/demo")
const read=name=>JSON.parse(readFileSync(join(root,name),"utf8"))
const index=read("index.json")

test("the public explorer contains study aggregates only",()=>{
  assert.deepEqual(index.cases.map(c=>[c.id,c.aggregate.n]),[
    ["Test_group",72],["Validation_group",73],
  ])
  assert.match(index.banner,/No individual scans/)
  assert.match(read("PROVENANCE.json").limitations,/unapproved/)
  for(const item of index.cases){
    assert.ok(item.aggregate.min_count>=Math.ceil(item.aggregate.n*.1))
    for(const asset of item.assets){
      assert.match(asset,/^[A-Za-z0-9_]+\.(nii\.gz|ply)$/)
      assert.ok(statSync(join(root,item.id,asset)).size<25*1024*1024)
    }
    const volume=gunzipSync(readFileSync(join(root,item.id,"FLAIR.nii.gz")))
    assert.equal(volume.readInt32LE(0),348)
    assert.deepEqual([42,44,46].map(i=>volume.readInt16LE(i)),[120,120,78])
  }
})
