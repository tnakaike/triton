// C019 -- decode, Scatter input0, consumer cat_1-kvCacheScatter
// all_gather
// tensor view_5-VirtualReshape_out, rank 5 (x, mb, out, y, out%), extents {x: 1, mb: 8, out: 2, y: 1, out%: 64}, f16
//
// source      16 view(s) = 16 piece(s) x 1 owner, ct 0, 2, ... 30 (stride 2)
// destination 1 piece(s) x 1 owner(s) -- NOT composed. Each core lands its own.
//
// if-store: the source is composed, the destination is this core's own
// scratchpad, and the box a core lands comes from the tile id:
//     x = 0
//     mb = 0
//     out = 0
//     y = 0
//     out% = 0
// The counterpart spelling is ../dist-store/, which composes both sides.
//
// LX start addresses are constants in ELEMENTS, from the record's
// lxStartAddress_ (bytes) divided by the element size.
// The highest region ends at byte 1900416: a device spec must give LX
// `reserved = 1900416` (or more) so the scheduler allocates above it.

#src0 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src1 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src2 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 5 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src3 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 5 >= 0, -d1 + 5 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src4 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 6 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src5 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 6 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src6 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 7 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src7 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 7 >= 0, -d1 + 7 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src8 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src9 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 1 >= 0, -d1 + 1 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src10 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 2 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src11 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 2 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src12 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 3 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src13 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 3 >= 0, -d1 + 3 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src14 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 4 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#src15 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 4 >= 0, d2 - 1 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#blk0 = affine_set<(d0, d1, d2, d3, d4) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 + 1 >= 0, d3 >= 0, -d3 >= 0, d4 >= 0, -d4 + 63 >= 0)>
#ord0 = affine_map<(d0, d1, d2, d3, d4) -> (d0, d1, d2, d3, d4)>

func.func @c019_decode_scatter_input0() {
  %c0 = arith.constant 0 : index
  %c128 = arith.constant 128 : index
  %c950144 = arith.constant 950144 : index
  %tid = ktdp.get_compute_tile_id : index

  // The source distribution: one view per partition, differing ONLY in
  // coordinate_set and ct_id. Identical to the dist-store form.
  %s0 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src0, memory_space = #ktdp.memory_space<ct_local, ct_id = 0>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>
  %s1 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src1, memory_space = #ktdp.memory_space<ct_local, ct_id = 2>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 2>>
  %s2 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src2, memory_space = #ktdp.memory_space<ct_local, ct_id = 20>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 20>>
  %s3 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src3, memory_space = #ktdp.memory_space<ct_local, ct_id = 22>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 22>>
  %s4 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src4, memory_space = #ktdp.memory_space<ct_local, ct_id = 24>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 24>>
  %s5 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src5, memory_space = #ktdp.memory_space<ct_local, ct_id = 26>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 26>>
  %s6 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src6, memory_space = #ktdp.memory_space<ct_local, ct_id = 28>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 28>>
  %s7 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src7, memory_space = #ktdp.memory_space<ct_local, ct_id = 30>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 30>>
  %s8 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src8, memory_space = #ktdp.memory_space<ct_local, ct_id = 4>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 4>>
  %s9 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src9, memory_space = #ktdp.memory_space<ct_local, ct_id = 6>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 6>>
  %s10 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src10, memory_space = #ktdp.memory_space<ct_local, ct_id = 8>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 8>>
  %s11 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src11, memory_space = #ktdp.memory_space<ct_local, ct_id = 10>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 10>>
  %s12 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src12, memory_space = #ktdp.memory_space<ct_local, ct_id = 12>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 12>>
  %s13 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src13, memory_space = #ktdp.memory_space<ct_local, ct_id = 14>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 14>>
  %s14 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src14, memory_space = #ktdp.memory_space<ct_local, ct_id = 16>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 16>>
  %s15 = ktdp.construct_memory_view %c950144, sizes: [1, 1, 1, 1, 64], strides: [64, 64, 64, 64, 1]
      {coordinate_set = #src15, memory_space = #ktdp.memory_space<ct_local, ct_id = 18>}
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 18>>

  %from = ktdp.construct_distributed_memory_view (%s0, %s1, %s2, %s3, %s4, %s5, %s6, %s7, %s8, %s9, %s10, %s11, %s12, %s13, %s14, %s15
      : memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 2>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 20>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 22>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 24>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 26>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 28>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 30>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 4>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 6>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 8>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 10>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 12>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 14>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 16>>, memref<1x1x1x1x64xf16, #ktdp.memory_space<ct_local, ct_id = 18>>) : memref<1x8x2x1x64xf16>

  // The landing: the piece, in THIS core's scratchpad. No ct_id, because a
  // core writes only its own; and the coordinate_set is a range over the
  // piece rather than a box in the tensor, because the view is local. It is
  // hoisted with its access tile above any guard.
  %land = ktdp.construct_memory_view %c128, sizes: [1, 8, 2, 1, 64], strides: [1024, 128, 64, 64, 1]
      {coordinate_set = #blk0, memory_space = #ktdp.memory_space<ct_local>}
      : memref<1x8x2x1x64xf16>
  %wt = ktdp.construct_access_tile %land[%c0, %c0, %c0, %c0, %c0]
      {access_tile_order = #ord0, access_tile_set = #blk0}
      : memref<1x8x2x1x64xf16> -> !ktdp.access_tile<1x8x2x1x64xindex>

  // Where in the tensor this core's box starts: one independent field of the
  // tile id per divided dimension. No branch, because nothing is selected --
  // the index is computed.

  // The movement. One load of a coordinate REGION -- which source partitions
  // that touches is the composed view's to resolve, exactly as in dist-store,
  // and a region may span several of them.
  %part = arith.cmpi eq, %tid, %c0 : index
  // Not every core takes part, so the load is guarded with the store: the
  // load IS the transfer, and a core that lands nothing must read nothing.
  scf.if %part {
    %rt = ktdp.construct_access_tile %from[%c0, %c0, %c0, %c0, %c0]
        {access_tile_order = #ord0, access_tile_set = #blk0}
        : memref<1x8x2x1x64xf16> -> !ktdp.access_tile<1x8x2x1x64xindex>
    %val = ktdp.load %rt : <1x8x2x1x64xindex> -> tensor<1x8x2x1x64xf16>
    ktdp.store %val, %wt : tensor<1x8x2x1x64xf16>, <1x8x2x1x64xindex>
  }

  return
}
