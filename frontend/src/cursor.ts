import { Matrix4, Vector3 } from "three"

export type Point = [number,number,number]

export function transform(affine: number[][], point: Point, inverse = false): Point {
  const matrix = new Matrix4().fromArray(affine.flat()).transpose()
  if (inverse) matrix.invert()
  return new Vector3(...point).applyMatrix4(matrix).toArray()
}
