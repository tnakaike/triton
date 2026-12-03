// C029 -- prefill, BatchMatMulV2 input1, consumer bmm_3-BMM_1
// grouped_all_gather_with_replication
// tensor bmm_3-wtAttnHeadBreak-VirtualReshape_out, rank 6 (x1, x, y, out, in, out%), extents {x1: 1, x: 8, y: 1, out: 2, in: 512, out%: 64}, f16
//
// source      32 view(s) = 32 piece(s) x 1 owner, ct 0..31
// destination 32 view(s) = 1 piece(s) x 32 owner(s), ct 0..31
// composed    source 1x8x1x2x512x64, destination 32x8x1x2x512x64 = 1x8x1x2x512x64 x 32 slot(s) per piece
//
// Both sides composed, so the function states the whole movement and needs no
// launch table to be read. The destination is a global view of disjoint
// slots, one per (piece, owner), so a core says which slot it writes:
//     x1 = 0
//     x = 0
//     y = 0
//     out = 0
//     in = 0
//     out% = 0
//     replica = (tid // 1) % 32, at 1 per slot on dimension 0
// Every core owns a slot. See README.md for the mapping and the provenance.
//
// LX start addresses are constants in ELEMENTS, from the record's
// lxStartAddress_ (bytes) divided by the element size.
// The highest region ends at byte 1081344: a device spec must give LX
// `reserved = 1081344` (or more) so the scheduler allocates above it.

#src0 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 63 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src1 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 63 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src2 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 128 >= 0, -d4 + 191 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src3 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 128 >= 0, -d4 + 191 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src4 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 192 >= 0, -d4 + 255 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src5 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 192 >= 0, -d4 + 255 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src6 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 192 >= 0, -d4 + 255 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src7 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 192 >= 0, -d4 + 255 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src8 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 256 >= 0, -d4 + 319 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src9 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 256 >= 0, -d4 + 319 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src10 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 256 >= 0, -d4 + 319 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src11 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 256 >= 0, -d4 + 319 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src12 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 63 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src13 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 320 >= 0, -d4 + 383 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src14 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 320 >= 0, -d4 + 383 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src15 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 320 >= 0, -d4 + 383 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src16 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 320 >= 0, -d4 + 383 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src17 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 384 >= 0, -d4 + 447 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src18 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 384 >= 0, -d4 + 447 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src19 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 384 >= 0, -d4 + 447 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src20 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 384 >= 0, -d4 + 447 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src21 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 448 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src22 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 448 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src23 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 63 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src24 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 448 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src25 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 448 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src26 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 64 >= 0, -d4 + 127 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src27 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 64 >= 0, -d4 + 127 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src28 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 4 >= 0, -d1 + 5 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 64 >= 0, -d4 + 127 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src29 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 6 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 64 >= 0, -d4 + 127 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src30 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 1 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 128 >= 0, -d4 + 191 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#src31 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 - 2 >= 0, -d1 + 3 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 - 128 >= 0, -d4 + 191 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst0 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 >= 0, -d0 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst1 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 1 >= 0, -d0 + 1 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst2 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 2 >= 0, -d0 + 2 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst3 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 3 >= 0, -d0 + 3 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst4 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 4 >= 0, -d0 + 4 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst5 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 5 >= 0, -d0 + 5 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst6 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 6 >= 0, -d0 + 6 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst7 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 7 >= 0, -d0 + 7 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst8 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 8 >= 0, -d0 + 8 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst9 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 9 >= 0, -d0 + 9 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst10 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 10 >= 0, -d0 + 10 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst11 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 11 >= 0, -d0 + 11 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst12 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 12 >= 0, -d0 + 12 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst13 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 13 >= 0, -d0 + 13 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst14 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 14 >= 0, -d0 + 14 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst15 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 15 >= 0, -d0 + 15 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst16 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 16 >= 0, -d0 + 16 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst17 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 17 >= 0, -d0 + 17 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst18 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 18 >= 0, -d0 + 18 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst19 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 19 >= 0, -d0 + 19 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst20 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 20 >= 0, -d0 + 20 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst21 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 21 >= 0, -d0 + 21 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst22 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 22 >= 0, -d0 + 22 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst23 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 23 >= 0, -d0 + 23 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst24 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 24 >= 0, -d0 + 24 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst25 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 25 >= 0, -d0 + 25 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst26 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 26 >= 0, -d0 + 26 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst27 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 27 >= 0, -d0 + 27 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst28 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 28 >= 0, -d0 + 28 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst29 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 29 >= 0, -d0 + 29 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst30 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 30 >= 0, -d0 + 30 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#dst31 = affine_set<(d0, d1, d2, d3, d4, d5) : (d0 - 31 >= 0, -d0 + 31 >= 0, d1 >= 0, -d1 + 7 >= 0, d2 >= 0, -d2 >= 0, d3 >= 0, -d3 + 1 >= 0, d4 >= 0, -d4 + 511 >= 0, d5 >= 0, -d5 + 63 >= 0)>
#ord0 = affine_map<(d0, d1, d2, d3, d4, d5) -> (d0, d1, d2, d3, d4, d5)>

func.func @c029_prefill_batchmatmulv2_input1() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %c16384 = arith.constant 16384 : index
  %tid = ktdp.get_compute_tile_id : index

  // The source distribution: one view per partition, differing ONLY in
  // coordinate_set and ct_id.
  %s0 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src0, memory_space = #ktdp.memory_space<ct_local, ct_id = 0>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>
  %s1 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src1, memory_space = #ktdp.memory_space<ct_local, ct_id = 1>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 1>>
  %s2 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src2, memory_space = #ktdp.memory_space<ct_local, ct_id = 10>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 10>>
  %s3 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src3, memory_space = #ktdp.memory_space<ct_local, ct_id = 11>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 11>>
  %s4 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src4, memory_space = #ktdp.memory_space<ct_local, ct_id = 12>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 12>>
  %s5 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src5, memory_space = #ktdp.memory_space<ct_local, ct_id = 13>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 13>>
  %s6 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src6, memory_space = #ktdp.memory_space<ct_local, ct_id = 14>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 14>>
  %s7 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src7, memory_space = #ktdp.memory_space<ct_local, ct_id = 15>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 15>>
  %s8 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src8, memory_space = #ktdp.memory_space<ct_local, ct_id = 16>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 16>>
  %s9 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src9, memory_space = #ktdp.memory_space<ct_local, ct_id = 17>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 17>>
  %s10 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src10, memory_space = #ktdp.memory_space<ct_local, ct_id = 18>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 18>>
  %s11 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src11, memory_space = #ktdp.memory_space<ct_local, ct_id = 19>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 19>>
  %s12 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src12, memory_space = #ktdp.memory_space<ct_local, ct_id = 2>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 2>>
  %s13 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src13, memory_space = #ktdp.memory_space<ct_local, ct_id = 20>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 20>>
  %s14 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src14, memory_space = #ktdp.memory_space<ct_local, ct_id = 21>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 21>>
  %s15 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src15, memory_space = #ktdp.memory_space<ct_local, ct_id = 22>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 22>>
  %s16 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src16, memory_space = #ktdp.memory_space<ct_local, ct_id = 23>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 23>>
  %s17 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src17, memory_space = #ktdp.memory_space<ct_local, ct_id = 24>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 24>>
  %s18 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src18, memory_space = #ktdp.memory_space<ct_local, ct_id = 25>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 25>>
  %s19 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src19, memory_space = #ktdp.memory_space<ct_local, ct_id = 26>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 26>>
  %s20 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src20, memory_space = #ktdp.memory_space<ct_local, ct_id = 27>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 27>>
  %s21 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src21, memory_space = #ktdp.memory_space<ct_local, ct_id = 28>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 28>>
  %s22 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src22, memory_space = #ktdp.memory_space<ct_local, ct_id = 29>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 29>>
  %s23 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src23, memory_space = #ktdp.memory_space<ct_local, ct_id = 3>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 3>>
  %s24 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src24, memory_space = #ktdp.memory_space<ct_local, ct_id = 30>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 30>>
  %s25 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src25, memory_space = #ktdp.memory_space<ct_local, ct_id = 31>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 31>>
  %s26 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src26, memory_space = #ktdp.memory_space<ct_local, ct_id = 4>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 4>>
  %s27 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src27, memory_space = #ktdp.memory_space<ct_local, ct_id = 5>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 5>>
  %s28 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src28, memory_space = #ktdp.memory_space<ct_local, ct_id = 6>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 6>>
  %s29 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src29, memory_space = #ktdp.memory_space<ct_local, ct_id = 7>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 7>>
  %s30 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src30, memory_space = #ktdp.memory_space<ct_local, ct_id = 8>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 8>>
  %s31 = ktdp.construct_memory_view %c0, sizes: [1, 2, 1, 2, 64, 64], strides: [16384, 8192, 8192, 4096, 64, 1]
      {coordinate_set = #src31, memory_space = #ktdp.memory_space<ct_local, ct_id = 9>}
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 9>>

  %from = ktdp.construct_distributed_memory_view (%s0, %s1, %s2, %s3, %s4, %s5, %s6, %s7, %s8, %s9, %s10, %s11, %s12, %s13, %s14, %s15, %s16, %s17, %s18, %s19, %s20, %s21, %s22, %s23, %s24, %s25, %s26, %s27, %s28, %s29, %s30, %s31
      : memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 1>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 10>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 11>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 12>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 13>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 14>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 15>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 16>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 17>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 18>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 19>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 2>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 20>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 21>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 22>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 23>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 24>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 25>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 26>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 27>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 28>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 29>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 3>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 30>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 31>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 4>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 5>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 6>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 7>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 8>>, memref<1x2x1x2x64x64xf16, #ktdp.memory_space<ct_local, ct_id = 9>>) : memref<1x8x1x2x512x64xf16>

  // The destination distribution, the same way. A piece with several owners
  // is that many views, one per owner, each a distinct SLOT of the composed
  // view: the slots of one piece stack on dimension 0, so their coordinate
  // sets are disjoint and no coordinate has two writers. Coordinates are the
  // composed view's own, starting at 0.
  %d0 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst0, memory_space = #ktdp.memory_space<ct_local, ct_id = 0>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>
  %d1 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst1, memory_space = #ktdp.memory_space<ct_local, ct_id = 1>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 1>>
  %d2 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst2, memory_space = #ktdp.memory_space<ct_local, ct_id = 2>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 2>>
  %d3 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst3, memory_space = #ktdp.memory_space<ct_local, ct_id = 3>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 3>>
  %d4 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst4, memory_space = #ktdp.memory_space<ct_local, ct_id = 4>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 4>>
  %d5 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst5, memory_space = #ktdp.memory_space<ct_local, ct_id = 5>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 5>>
  %d6 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst6, memory_space = #ktdp.memory_space<ct_local, ct_id = 6>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 6>>
  %d7 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst7, memory_space = #ktdp.memory_space<ct_local, ct_id = 7>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 7>>
  %d8 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst8, memory_space = #ktdp.memory_space<ct_local, ct_id = 8>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 8>>
  %d9 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst9, memory_space = #ktdp.memory_space<ct_local, ct_id = 9>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 9>>
  %d10 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst10, memory_space = #ktdp.memory_space<ct_local, ct_id = 10>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 10>>
  %d11 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst11, memory_space = #ktdp.memory_space<ct_local, ct_id = 11>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 11>>
  %d12 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst12, memory_space = #ktdp.memory_space<ct_local, ct_id = 12>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 12>>
  %d13 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst13, memory_space = #ktdp.memory_space<ct_local, ct_id = 13>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 13>>
  %d14 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst14, memory_space = #ktdp.memory_space<ct_local, ct_id = 14>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 14>>
  %d15 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst15, memory_space = #ktdp.memory_space<ct_local, ct_id = 15>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 15>>
  %d16 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst16, memory_space = #ktdp.memory_space<ct_local, ct_id = 16>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 16>>
  %d17 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst17, memory_space = #ktdp.memory_space<ct_local, ct_id = 17>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 17>>
  %d18 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst18, memory_space = #ktdp.memory_space<ct_local, ct_id = 18>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 18>>
  %d19 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst19, memory_space = #ktdp.memory_space<ct_local, ct_id = 19>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 19>>
  %d20 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst20, memory_space = #ktdp.memory_space<ct_local, ct_id = 20>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 20>>
  %d21 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst21, memory_space = #ktdp.memory_space<ct_local, ct_id = 21>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 21>>
  %d22 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst22, memory_space = #ktdp.memory_space<ct_local, ct_id = 22>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 22>>
  %d23 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst23, memory_space = #ktdp.memory_space<ct_local, ct_id = 23>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 23>>
  %d24 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst24, memory_space = #ktdp.memory_space<ct_local, ct_id = 24>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 24>>
  %d25 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst25, memory_space = #ktdp.memory_space<ct_local, ct_id = 25>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 25>>
  %d26 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst26, memory_space = #ktdp.memory_space<ct_local, ct_id = 26>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 26>>
  %d27 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst27, memory_space = #ktdp.memory_space<ct_local, ct_id = 27>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 27>>
  %d28 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst28, memory_space = #ktdp.memory_space<ct_local, ct_id = 28>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 28>>
  %d29 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst29, memory_space = #ktdp.memory_space<ct_local, ct_id = 29>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 29>>
  %d30 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst30, memory_space = #ktdp.memory_space<ct_local, ct_id = 30>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 30>>
  %d31 = ktdp.construct_memory_view %c16384, sizes: [1, 8, 1, 2, 512, 64], strides: [524288, 65536, 65536, 32768, 64, 1]
      {coordinate_set = #dst31, memory_space = #ktdp.memory_space<ct_local, ct_id = 31>}
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 31>>

  %to = ktdp.construct_distributed_memory_view (%d0, %d1, %d2, %d3, %d4, %d5, %d6, %d7, %d8, %d9, %d10, %d11, %d12, %d13, %d14, %d15, %d16, %d17, %d18, %d19, %d20, %d21, %d22, %d23, %d24, %d25, %d26, %d27, %d28, %d29, %d30, %d31
      : memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 0>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 1>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 2>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 3>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 4>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 5>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 6>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 7>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 8>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 9>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 10>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 11>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 12>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 13>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 14>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 15>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 16>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 17>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 18>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 19>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 20>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 21>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 22>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 23>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 24>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 25>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 26>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 27>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 28>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 29>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 30>>, memref<1x8x1x2x512x64xf16, #ktdp.memory_space<ct_local, ct_id = 31>>) : memref<32x8x1x2x512x64xf16>

  // Which of the slots is this core's: its position in its piece's owner
  // list, stacked on dimension 0 of the composed destination.
  %i_rep = arith.remsi %tid, %c32 : index

  // The movement: one load of a coordinate REGION -- which source partitions
  // that touches is the composed view's to resolve, and a region may span
  // several -- and one store into this core's own slot of the destination.
  %rt = ktdp.construct_access_tile %from[%c0, %c0, %c0, %c0, %c0, %c0]
      {access_tile_order = #ord0, access_tile_set = #dst0}
      : memref<1x8x1x2x512x64xf16> -> !ktdp.access_tile<1x8x1x2x512x64xindex>
  %val = ktdp.load %rt : <1x8x1x2x512x64xindex> -> tensor<1x8x1x2x512x64xf16>
  %wt = ktdp.construct_access_tile %to[%i_rep, %c0, %c0, %c0, %c0, %c0]
      {access_tile_order = #ord0, access_tile_set = #dst0}
      : memref<32x8x1x2x512x64xf16> -> !ktdp.access_tile<1x8x1x2x512x64xindex>
  ktdp.store %val, %wt : tensor<1x8x1x2x512x64xf16>, <1x8x1x2x512x64xindex>

  return
}
