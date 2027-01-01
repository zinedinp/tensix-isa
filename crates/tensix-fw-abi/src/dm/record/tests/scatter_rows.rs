use super::*;

/// Every index's row written in face order, 32-bit datums, the indices along a row.
const PLAIN: ScatterRowsWord = ScatterRowsWord::from_bits(0);
/// [`PLAIN`] of a BF16 tensor.
const BF16: ScatterRowsWord = PLAIN.with(ScatterRowsFlags::BF16);
/// [`PLAIN`] with its indices down a column.
const COLUMN: ScatterRowsWord = PLAIN.with(ScatterRowsFlags::COLUMN);

/// The writes a `SCATTER_ROWS` of distinct `values` must make, from the
/// face layout (`face_index`) and `TensorRef::tile`, independently of
/// `expand`'s arithmetic: staged row `r`'s two face-rows of each tile
/// column to row `values[r]`'s, the ports rotating.
fn scattered(x: &TensorRef, values: &[u32], j0: u32, cols: u32) -> Vec<[u32; 8]> {
    let mut want = Vec::new();
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = x.tile(v / 32, j0 + j).unwrap();
            for h in 0..2usize {
                let to = u64::from(off)
                    + TILE_DATA
                    + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                let from = u64::from(STAGE)
                    + u64::from(j) * TILE_SLOT
                    + TILE_DATA
                    + 4 * crate::dm::face_index(r, 16 * h) as u64;
                let n = want.len() as u32;
                want.push([op::WRITE, ch, n % PORTS, to as u32, from as u32, 64, 0, 0]);
            }
        }
    }
    want
}

/// Each index's staged row goes to its two face-rows of every tile column
/// of the destination -- across a channel wrap mid-row, a view that starts
/// mid-grid, the first and last rows, and a row either side of a tile --
/// with the indices in a row of their tile or in a column of it.
#[test]
fn scatter_rows_writes_the_face_rows_of_each_index() {
    let mut x = t(3, 5);
    x.first = 2;
    let bound = 100;
    let values = [
        0u32, 99, 31, 32, 33, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14,
        15, 18, 19, 20, 21, 22, 23, 24,
    ];
    let (j0, cols) = (1u32, 3u32);
    let want = scattered(&x, &values, j0, cols);
    for (word, l1) in [
        (
            PLAIN,
            std::boxed::Box::new(l1_of(&values)) as std::boxed::Box<dyn FnMut(u32) -> u32>,
        ),
        (COLUMN, std::boxed::Box::new(l1_column_of(&values))),
    ] {
        let rec = scatter(x, bound, values.len() as u32, j0, cols, word);
        let mut got = Vec::new();
        expand_writes(&rec, l1, |e| {
            got.push(e);
            Ok(())
        })
        .unwrap();
        assert_eq!(got, want, "{word:?}");
        // What a GDDR write needs: congruent mod 16 (and these mod 64).
        for e in &got {
            assert_eq!(e[3] % 64, e[4] % 64);
        }
    }
}

/// A BF16 tensor's rows (a BF16 KV cache's write): the expansion's writes, run
/// against an L1 and a GDDR of bytes, put every datum of each staged row in its destination
/// row, bit for bit, where the face layout (`face_index`) says, independently of `expand`'s
/// arithmetic, and write nothing else. Every write is 32 bytes, congruent mod 16 (what a
/// write needs); rows of both parities are written straight. A BF16 flag on an FP32 tensor,
/// and an FP32 record on a BF16 one, are refused.
#[test]
fn scatter_rows_writes_bf16_rows_whole() {
    let mut x = t(3, 5);
    x.first = 2;
    x.slot = BF16_TILE_SLOT as u32;
    let bound = 100;
    let values = [0u32, 99, 31, 32, 33, 5, 64, 17, 16, 63, 95, 1, 2, 3, 4, 6];
    let (j0, cols, count) = (1u32, 3u32, values.len() as u32);
    let rec = scatter(x, bound, count, j0, cols, BF16);
    let mut got = Vec::new();
    expand_writes(&rec, l1_of(&values), |e| {
        got.push(e);
        Ok(())
    })
    .unwrap();
    assert_eq!(got.len() as u32, count * cols * 2);
    let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
    let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
    let mut parities = [0; 2];
    for e in &got {
        assert_eq!(e[0], op::WRITE);
        assert_eq!((e[5], e[3] % 16), (32, e[4] % 16), "{e:x?}");
        parities[usize::from((e[3] ^ e[4]) % 64 != 0)] += 1;
        for b in 0..32 {
            assert!(gddr.insert((e[1], e[3] + b), staged(e[4] + b)).is_none());
        }
    }
    assert!(parities[0] > 0 && parities[1] > 0, "{parities:?}");
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = x.tile_in(v / 32, j0 + j, BF16_TILE_SLOT).unwrap();
            for c in 0..32 {
                let to =
                    off + TILE_DATA as u32 + 2 * crate::dm::face_index((v % 32) as usize, c) as u32;
                let from = STAGE
                    + j * TILE_SLOT as u32
                    + TILE_DATA as u32
                    + 2 * crate::dm::face_index(r, c) as u32;
                for b in 0..2 {
                    assert_eq!(gddr[&(ch, to + b)], staged(from + b), "row {v} column {c}");
                }
            }
        }
    }
    // The flag and the tensor's slots agree, or nothing is written.
    let mut fp32 = x;
    fp32.slot = 0;
    for rec in [
        scatter(fp32, bound, count, j0, cols, BF16),
        scatter(x, bound, count, j0, cols, PLAIN),
    ] {
        assert_eq!(
            expand_writes(&rec, l1_of(&values), |_| Ok(())),
            Err(MoverError::RANGE)
        );
    }
}

/// When indices repeat, only the last of them is written -- its staged
/// row, not an earlier one's -- whichever positions they are in.
#[test]
fn scatter_rows_writes_a_repeated_row_once_from_its_last_index() {
    let x = t(2, 2);
    let values = [5u32, 7, 5, 9, 7, 7, 40];
    let rec = scatter(x, 64, values.len() as u32, 0, 2, PLAIN);
    let mut got = Vec::new();
    expand_writes(&rec, l1_of(&values), |e| {
        got.push(e);
        Ok(())
    })
    .unwrap();
    // The staged rows written: 2 (row 5), 3 (row 9), 5 (row 7), 6 (row 40).
    let mut want = Vec::new();
    for (r, v) in [(2usize, 5u32), (3, 9), (5, 7), (6, 40)] {
        for j in 0..2 {
            let (ch, off) = x.tile(v / 32, j).unwrap();
            for h in 0..2usize {
                let to = u64::from(off)
                    + TILE_DATA
                    + 4 * crate::dm::face_index((v % 32) as usize, 16 * h) as u64;
                let from = u64::from(STAGE)
                    + u64::from(j) * TILE_SLOT
                    + TILE_DATA
                    + 4 * crate::dm::face_index(r, 16 * h) as u64;
                want.push((ch, to as u32, from as u32));
            }
        }
    }
    let got: Vec<_> = got.iter().map(|e| (e[1], e[3], e[4])).collect();
    assert_eq!(got, want);
}

/// Records that split one batch's indices into ranges make, between them,
/// exactly the writes of one record over them all, each once: a repeated
/// row only from its last index, whichever range that is in. A range that
/// is empty, reversed or past 32 is refused.
#[test]
fn scatter_rows_ranges_split_one_records_writes() {
    let x = t(2, 3);
    let values = [5u32, 7, 5, 9, 7, 7, 40, 3, 9, 12, 5];
    let n = values.len() as u32;
    let writes = |word: ScatterRowsWord| {
        let rec = scatter(x, 64, n, 1, 2, word);
        let mut got = Vec::new();
        expand_writes(&rec, l1_of(&values), |e| {
            got.push(e);
            Ok(())
        })
        .map(|()| got)
    };
    let whole = writes(PLAIN).unwrap();
    for cuts in [&[0u32, 11][..], &[0, 3, 11], &[0, 1, 6, 9, 11], &[0, 4, 32]] {
        let mut split = Vec::new();
        for w in cuts.windows(2) {
            split.extend(writes(PLAIN.with_range(w[0]..w[1])).unwrap());
        }
        let addresses = |v: &[[u32; 8]]| {
            let mut a: Vec<_> = v.iter().map(|e| (e[1], e[3], e[4])).collect();
            a.sort_unstable();
            a
        };
        assert_eq!(addresses(&split), addresses(&whole), "{cuts:?}");
        let mut to: Vec<_> = split.iter().map(|e| (e[1], e[3])).collect();
        to.sort_unstable();
        to.dedup();
        assert_eq!(to.len(), split.len(), "{cuts:?}: an address written twice");
    }
    for bad in [(3, 3), (5, 2), (0, 33), (40, 41)] {
        assert_eq!(
            writes(ScatterRowsWord::from_bits(bad.0 << 8 | bad.1 << 16)),
            Err(MoverError::RANGE),
            "{bad:?}"
        );
    }
}

/// What a `SCATTER_ROWS` of distinct `values` must leave in GDDR, datum by datum, from the
/// face layout (`face_index`) and `TensorRef::tile_in` alone: each staged row's datums of
/// every tile column at its index's row. `writes`, run against an L1 of patterned bytes and
/// a GDDR of bytes, must put exactly those bytes there, write nothing else, and write no
/// address twice. An `Err` names the first datum that differs.
fn check_scatter_bytes(
    x: &TensorRef,
    values: &[u32],
    j0: u32,
    cols: u32,
    writes: &[[u32; 8]],
) -> Result<(), std::string::String> {
    let (elem, slot) = match x.slot {
        0 => (4u32, TILE_SLOT),
        s => (2, u64::from(s)),
    };
    let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
    let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
    for e in writes {
        if e[0] != op::WRITE || e[3] % 16 != e[4] % 16 {
            return Err(std::format!("not a congruent write: {e:x?}"));
        }
        for b in 0..e[5] {
            if gddr.insert((e[1], e[3] + b), staged(e[4] + b)).is_some() {
                return Err(std::format!("{:x?} written twice", (e[1], e[3] + b)));
            }
        }
    }
    let mut want = 0;
    for (r, &v) in values.iter().enumerate() {
        for j in 0..cols {
            let (ch, off) = x.tile_in(v / 32, j0 + j, slot).unwrap();
            for c in 0..32 {
                let to = off
                    + TILE_DATA as u32
                    + elem * crate::dm::face_index((v % 32) as usize, c) as u32;
                let from = STAGE
                    + j * TILE_SLOT as u32
                    + TILE_DATA as u32
                    + elem * crate::dm::face_index(r, c) as u32;
                for b in 0..elem {
                    want += 1;
                    if gddr.get(&(ch, to + b)) != Some(&staged(from + b)) {
                        return Err(std::format!("row {v} tile column {j} datum {c}"));
                    }
                }
            }
        }
    }
    match gddr.len() == want {
        true => Ok(()),
        false => Err(std::format!("{} bytes written, {want} wanted", gddr.len())),
    }
}

/// A whole tile row (a prefill chunk's cache write): 32 consecutive indices
/// from a multiple of 32 are one write of each tile column's data, FP32 or BF16, across a
/// channel wrap and from a view that starts mid-grid, and leave GDDR exactly as the face-row
/// writes would. Indices that are not such a row -- misaligned, 31 of them, a gap, out of
/// order, or a range short of all 32 -- keep the face-row writes, with the same bytes.
#[test]
fn scatter_rows_writes_a_whole_tile_row_as_tiles() {
    let (bound, j0, cols) = (128u32, 1u32, 4u32);
    let run = |x: TensorRef, values: &[u32], word: ScatterRowsWord| {
        let mut got = Vec::new();
        expand_writes(
            &scatter(x, bound, values.len() as u32, j0, cols, word),
            l1_of(values),
            |e| {
                got.push(e);
                Ok(())
            },
        )
        .unwrap();
        got
    };
    let from = |v0: u32, n: u32| (v0..v0 + n).collect::<Vec<_>>();
    let mut gap = from(32, 32);
    gap[31] = 0;
    let mut swapped = from(64, 32);
    swapped.swap(3, 4);
    for (half, data) in [(false, 4096), (true, 2048)] {
        let mut x = t(3, 6);
        x.first = 2;
        let word = if half {
            x.slot = BF16_TILE_SLOT as u32;
            BF16
        } else {
            PLAIN
        };
        for v0 in [0u32, 32, 64, 96] {
            let values = from(v0, 32);
            for word in [word, word.with_range(0..32)] {
                let got = run(x, &values, word);
                assert_eq!(got.len() as u32, cols, "{v0} {word:?}");
                assert!(got.iter().all(|e| e[5] == data), "{got:x?}");
                check_scatter_bytes(&x, &values, j0, cols, &got).unwrap();
            }
        }
        for values in [
            from(36, 32),
            from(48, 32),
            from(32, 31),
            gap.clone(),
            swapped.clone(),
        ] {
            let got = run(x, &values, word);
            assert_eq!(got.len(), values.len() * cols as usize * 2, "{values:?}");
            check_scatter_bytes(&x, &values, j0, cols, &got).unwrap();
        }
        // A batch split between records keeps its face-rows, and the parts make the whole.
        let values = from(32, 32);
        let mut split = run(x, &values, word.with_range(0..16));
        split.extend(run(x, &values, word.with_range(16..32)));
        assert_eq!(split.len(), 32 * cols as usize * 2);
        check_scatter_bytes(&x, &values, j0, cols, &split).unwrap();
        // The check sees a tile write in the wrong place: misaligned indices written as
        // tile row 36 / 32 is the negative control.
        let values = from(36, 32);
        let wrong: Vec<_> = (0..cols)
            .map(|j| {
                let slot = if half { BF16_TILE_SLOT } else { TILE_SLOT };
                let (ch, off) = x.tile_in(1, j0 + j, slot).unwrap();
                let from = STAGE + j * TILE_SLOT as u32 + TILE_DATA as u32;
                [op::WRITE, ch, 0, off + TILE_DATA as u32, from, data, 0, 0]
            })
            .collect();
        assert!(check_scatter_bytes(&x, &values, j0, cols, &wrong).is_err());
    }
}

/// An index at or past `bound`, or a negative one, is `DOMAIN` before a
/// single write is issued, wherever it is; the host's `expand` reads
/// every index as 0 (one row, written once) and checks the geometry.
#[test]
fn scatter_rows_refuses_an_index_out_of_range_before_any_write() {
    let x = t(4, 3);
    for (values, ok) in [
        ([0u32, 99, 5], true),
        ([0, 100, 5], false),
        ([0, 1, 100], false),
        ([u32::MAX, 1, 2], false),
        ([1, 2, 0x8000_0000], false),
    ] {
        let rec = scatter(x, 100, values.len() as u32, 0, 3, PLAIN);
        let mut issued = 0;
        let got = expand_writes(&rec, l1_of(&values), |_| {
            issued += 1;
            Ok(())
        });
        if ok {
            assert_eq!((got, issued), (Ok(()), 3 * 3 * 2), "{values:?}");
        } else {
            assert_eq!((got, issued), (Err(MoverError::DOMAIN), 0), "{values:?}");
        }
    }
    let rec = scatter(x, 100, 4, 0, 3, COLUMN);
    let mut issued = 0;
    expand(&rec, |_| {
        issued += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(issued, 3 * 2);
}

#[test]
fn scatter_rows_refuses_what_it_should() {
    let x = t(3, 4);
    let ok = scatter(x, 64, 3, 1, 3, PLAIN);
    let run = |rec: &[[u32; 8]]| expand_writes(rec, |_| 0, |_| Ok(()));
    assert_eq!(run(&ok), Ok(()));
    // The reader's code does not hold it, nor does its mover run it.
    assert_eq!(
        expand_reads(&ok, |_| 0, |_| Ok(())),
        Err(MoverError::DIRECTION)
    );
    assert_eq!(direction(SCATTER_ROWS), Some(Direction::Write));
    assert_eq!(len(SCATTER_ROWS), 3);
    assert!(crate::dm::Mover::NC.permits(SCATTER_ROWS));
    assert!(!crate::dm::Mover::B.permits(SCATTER_ROWS));
    for (word, value, want) in [
        (2, 0, MoverError::LENGTH),       // no indices
        (2, 33, MoverError::LENGTH),      // more than a tile of them
        (3, 0, MoverError::LENGTH),       // no rows
        (3, 1 << 31, MoverError::LENGTH), // more than an I32 names
        (5, 0, MoverError::LENGTH),       // no tile columns
        (4, 2, MoverError::RANGE),        // columns 2..5 of 4
        (5, 4, MoverError::RANGE),        // columns 1..5 of 4
        (7, 1, MoverError::RANGE),        // 16-bit datums are not implemented
        (7, 8, MoverError::RANGE),        // an unknown flag
    ] {
        let mut bad = ok;
        bad[0][word] = value;
        assert_eq!(run(&bad), Err(want), "word {word} = {value:#x}");
    }
    let wide = TensorRef {
        ct: 1 << 16,
        ..t(3, 1)
    };
    assert_eq!(
        run(&scatter(wide, i32::MAX as u32, 3, 0, 3, PLAIN)),
        Err(MoverError::RANGE)
    );
    let mut none = ok;
    none[1][0] = 0;
    assert_eq!(run(&none), Err(MoverError::RANGE));
}

/// A block-float tensor's rows (a BFP8, BFP4 or BFP2 KV cache's write,
/// `docs/plans/block-float-kv.md` K1): the expansion's entries, run against an L1 and a GDDR
/// of bytes (`COPY_BYTES` inside L1, `WRITE`s out), put each staged row's datums and its two
/// exponents in its destination row, where the tile image says (`TileImage`'s offsets,
/// independently of `expand`'s arithmetic), and write no other byte. Every write is congruent
/// mod 16; a copy goes to the staged slot's tail, and no aside is written twice. Indices of
/// every residue mod 32 are among them, so both straight writes and copied ones are made.
#[test]
fn scatter_rows_writes_block_float_rows_and_their_exponents() {
    use crate::tile::{L1Format, TileImage};
    let values: std::vec::Vec<u32> = (0..32u32).map(|r| (r * 37 + 5) % 100).collect();
    let (j0, cols, count, bound) = (1u32, 3u32, values.len() as u32, 100u32);
    for format in [L1Format::Bfp8, L1Format::Bfp4, L1Format::Bfp2] {
        let tile = crate::format::TileFormat::new(format);
        let image: TileImage = tile.image();
        let slot = tile.slot_bytes();
        let mut x = t(3, 5);
        x.first = 2;
        let word = ScatterRowsWord::block_float(format).unwrap();
        for range in [None, Some(3..29)] {
            let ranged = range.clone().map_or(word, |rows| word.with_range(rows));
            let rec = scatter(x, bound, count, j0, cols, ranged);
            let mut got = std::vec::Vec::new();
            expand_writes(&rec, l1_of(&values), |e| {
                got.push(e);
                Ok(())
            })
            .unwrap();
            let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
            let mut l1 = std::collections::HashMap::<u32, u8>::new();
            let mut asides = std::collections::HashSet::<u32>::new();
            let mut gddr = std::collections::HashMap::<(u32, u32), u8>::new();
            let mut copies = 0;
            for e in &got {
                match e[0] {
                    op::COPY_BYTES => {
                        copies += 1;
                        let j = (e[2] - STAGE) / TILE_SLOT as u32;
                        let tail = STAGE + j * TILE_SLOT as u32 + ScatterRowsWord::ASIDE;
                        assert!(e[2] >= tail && e[2] + e[3] <= tail + 2048, "{e:x?}");
                        for b in 0..e[3] {
                            let v = *l1.get(&(e[1] + b)).unwrap_or(&staged(e[1] + b));
                            assert!(asides.insert(e[2] + b), "an aside written twice: {e:x?}");
                            l1.insert(e[2] + b, v);
                        }
                    }
                    op::WRITE => {
                        assert_eq!(e[3] % 16, e[4] % 16, "{e:x?}");
                        for b in 0..e[5] {
                            let v = *l1.get(&(e[4] + b)).unwrap_or(&staged(e[4] + b));
                            assert!(gddr.insert((e[1], e[3] + b), v).is_none(), "{e:x?}");
                        }
                    }
                    other => panic!("entry {other:#x}"),
                }
            }
            assert!(copies > 0, "{format:?}: some piece needs its aside");
            let rows: std::vec::Vec<(usize, u32)> = values
                .iter()
                .enumerate()
                .filter(|&(r, _)| range.as_ref().is_none_or(|rows| rows.contains(&(r as u32))))
                .map(|(r, &v)| (r, v))
                .collect();
            let mut want_bytes = 0;
            for &(r, v) in &rows {
                for j in 0..cols {
                    let (ch, off) = x.tile_in(v / 32, j0 + j, slot).unwrap();
                    let from = STAGE + j * TILE_SLOT as u32;
                    // The image's offsets count its header, which a block-float slot does not hold.
                    let header = image.header_bytes();
                    let mut bytes = std::collections::BTreeSet::new();
                    for c in 0..32usize {
                        let to_i = crate::dm::face_index((v % 32) as usize, c);
                        let from_i = crate::dm::face_index(r, c);
                        let (te, fe) = (
                            (image.exponent_byte_offset(to_i).unwrap() - header) as u32,
                            (image.exponent_byte_offset(from_i).unwrap() - header) as u32,
                        );
                        assert_eq!(
                            gddr[&(ch, off + te)],
                            staged(from + fe),
                            "{format:?} row {v} exponent of column {c}"
                        );
                        bytes.insert(te);
                        let bits = format.datum_bits() as usize;
                        let (td, fd) = (
                            image.datum_bit_offset(to_i) / 8 - header,
                            image.datum_bit_offset(from_i) / 8 - header,
                        );
                        // A datum's byte (BFP4 and BFP2 share one between neighbours of a face-row).
                        assert_eq!(
                            gddr[&(ch, off + td as u32)],
                            staged(from + fd as u32),
                            "{format:?} row {v} column {c}, {bits} bits"
                        );
                        bytes.insert(td as u32);
                    }
                    want_bytes += bytes.len();
                }
            }
            assert_eq!(
                gddr.len(),
                want_bytes,
                "{format:?}: only the rows' bytes are written"
            );
        }
        // A block-float flag beside BF16's, on a tensor naming BF16 slots, or naming a format
        // without exponents, writes nothing.
        let mut bf16 = x;
        bf16.slot = BF16_TILE_SLOT as u32;
        let no_exponents =
            ScatterRowsWord::from_bits(gather_format_code(L1Format::Bf16).unwrap() << 24);
        for rec in [
            scatter(x, bound, count, j0, cols, word.with(ScatterRowsFlags::BF16)),
            scatter(bf16, bound, count, j0, cols, word),
            scatter(x, bound, count, j0, cols, no_exponents),
        ] {
            assert_eq!(
                expand_writes(&rec, l1_of(&values), |_| Ok(())),
                Err(crate::dm::MoverError::RANGE)
            );
        }
    }
}

/// A block-float tile row written whole (a prefill chunk's keys or values into a BFP8, BFP4
/// or BFP2 cache, the whole-tile write and `docs/plans/block-float-kv.md` K1 together): one
/// write a tile column of its exponents and datums, inside the format's slot, leaving GDDR
/// byte for byte as the same rows written in two halves (the face-row path, its asides
/// included). The negative control: an FP32 tile's 4,096 bytes overrun the slot.
#[test]
fn scatter_rows_writes_a_whole_block_float_tile_row_as_tiles() {
    use crate::tile::L1Format;
    let (bound, j0, cols) = (128u32, 1u32, 4u32);
    let staged = |at: u32| (at.wrapping_mul(2_654_435_761) >> 11) as u8;
    // The entries run against an L1 of patterned bytes and a GDDR of bytes.
    let apply = |got: &[[u32; 8]], gddr: &mut std::collections::HashMap<(u32, u32), u8>| {
        let mut l1 = std::collections::HashMap::<u32, u8>::new();
        for e in got {
            match e[0] {
                op::COPY_BYTES => {
                    for b in 0..e[3] {
                        let v = *l1.get(&(e[1] + b)).unwrap_or(&staged(e[1] + b));
                        l1.insert(e[2] + b, v);
                    }
                }
                op::WRITE => {
                    assert_eq!(e[3] % 16, e[4] % 16, "{e:x?}");
                    for b in 0..e[5] {
                        let v = *l1.get(&(e[4] + b)).unwrap_or(&staged(e[4] + b));
                        gddr.insert((e[1], e[3] + b), v);
                    }
                }
                other => panic!("entry {other:#x}"),
            }
        }
    };
    for format in [L1Format::Bfp8, L1Format::Bfp4, L1Format::Bfp2] {
        let tile = crate::format::TileFormat::new(format);
        let slot = tile.slot_bytes() as u32;
        let row_bytes = format.datum_bits() * 16 / 8;
        let mut x = t(3, 6);
        x.first = 2;
        let word = ScatterRowsWord::block_float(format).unwrap();
        for v0 in [0u32, 32, 64, 96] {
            let values: std::vec::Vec<u32> = (v0..v0 + 32).collect();
            let run = |word: ScatterRowsWord| {
                let mut got = std::vec::Vec::new();
                expand_writes(
                    &scatter(x, bound, 32, j0, cols, word),
                    l1_of(&values),
                    |e| {
                        got.push(e);
                        Ok(())
                    },
                )
                .unwrap();
                got
            };
            let whole = run(word);
            assert_eq!(
                whole.len() as u32,
                cols,
                "{format:?} {v0}: a write a tile column"
            );
            for e in &whole {
                assert_eq!((e[0], e[5]), (op::WRITE, 64 + 64 * row_bytes), "{format:?}");
                assert!(e[5] <= slot, "{format:?}: inside the slot");
            }
            let mut want = std::collections::HashMap::new();
            apply(&run(word.with_range(0..16)), &mut want);
            apply(&run(word.with_range(16..32)), &mut want);
            let mut got = std::collections::HashMap::new();
            apply(&whole, &mut got);
            assert_eq!(got, want, "{format:?} {v0}: the face-row path's bytes");
            // The negative control: FP32's tile data in this slot writes past it.
            let mut over = whole.clone();
            for e in &mut over {
                e[5] = 4096;
            }
            let mut wrong = std::collections::HashMap::new();
            apply(&over, &mut wrong);
            assert_ne!(wrong, want, "{format:?}: the check sees an overrun");
        }
    }
}
