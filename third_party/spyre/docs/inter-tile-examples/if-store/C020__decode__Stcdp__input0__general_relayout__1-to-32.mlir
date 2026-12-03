// C020 -- decode, Stcdp input0, consumer embedding-Output-Stcdp
// general_relayout
// tensor embedding_out, rank 4 (y, mb, out, out%), extents {y: 1, mb: 1, out: 64, out%: 64}, f16
//
// source       1 view(s) = 1 piece(s) x 1 owner, ct 0
// destination 32 piece(s) x 1 owner(s) -- NOT composed. Each core lands its own.
//
// if-store: the source is composed, the destination is this core's own
// scratchpad, and the box a core lands comes from the tile id:
//     y = 0
//     mb = 0
//     out = ((tid // 1) % 32) * 2
//     out% = 0
// The counterpart spelling is ../dist-store/, which composes both sides.
//
// LX start addresses are constants in ELEMENTS, from the record's
// lxStartAddress_ (bytes) divided by the element size.
// The highest region ends at byte 8448: a device spec must give LX
// `reserved = 8448` (or more) so the scheduler allocates above it.

#src0 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 63 >= 0, d3 >= 0, -d3 + 63 >= 0)>
#blk0 = affine_set<(d0, d1, d2, d3) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 + 63 >= 0)>
#ord0 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

func.func @c020_decode_stcdp_input0() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c32 = arith.constant 32 : index
  %c4096 = arith.constant 4096 : index
  %tid = ktdp.get_compute_tile_id : index

  // Where this core lands in its scratchpad: the record places owners at
  // different addresses, so the tile id selects it.
  %land_at = scf.index_switch %tid -> index
  case 0 {
    scf.yield %c4096 : index
  }
  default {
    scf.yield %c0 : index
  }

  // The source distribution: one view per partition, differing ONLY in
  // coordinate_set and ct_id. Identical to the dist-store form.
  %s0 = ktdp.construct_memory_view %c0, sizes: [1, 1, 64, 64], strides: [4096, 4096, 64, 1]
      {coordinate_set = #src0, memory_space = #ktdp.memory_space<ct_local, ct_id = 0>}
      : memref<1x1x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>

  %from = ktdp.construct_distributed_memory_view (%s0
      : memref<1x1x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>) : memref<1x1x64x64xf16>

  // The landing: the piece, in THIS core's scratchpad. No ct_id, because a
  // core writes only its own; and the coordinate_set is a range over the
  // piece rather than a box in the tensor, because the view is local. It is
  // hoisted with its access tile above any guard.
  %land = ktdp.construct_memory_view %land_at, sizes: [1, 1, 2, 64], strides: [128, 128, 64, 1]
      {coordinate_set = #blk0, memory_space = #ktdp.memory_space<ct_local>}
      : memref<1x1x2x64xf16>
  %wt = ktdp.construct_access_tile %land[%c0, %c0, %c0, %c0]
      {access_tile_order = #ord0, access_tile_set = #blk0}
      : memref<1x1x2x64xf16> -> !ktdp.access_tile<1x1x2x64xindex>

  // Where in the tensor this core's box starts: one independent field of the
  // tile id per divided dimension. No branch, because nothing is selected --
  // the index is computed.
  %i_out = arith.remsi %tid, %c32 : index
  %o_out = arith.muli %i_out, %c2 : index

  // The movement. One load of a coordinate REGION -- which source partitions
  // that touches is the composed view's to resolve, exactly as in dist-store,
  // and a region may span several of them.
  %rt = ktdp.construct_access_tile %from[%c0, %c0, %o_out, %c0]
      {access_tile_order = #ord0, access_tile_set = #blk0}
      : memref<1x1x64x64xf16> -> !ktdp.access_tile<1x1x2x64xindex>
  %val = ktdp.load %rt : <1x1x2x64xindex> -> tensor<1x1x2x64xf16>
  ktdp.store %val, %wt : tensor<1x1x2x64xf16>, <1x1x2x64xindex>

  return
}
