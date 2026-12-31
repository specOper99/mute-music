//! Turns the file of the strong model, as its author published it, into the one
//! this program reads. `tools/export_strong.py` does the same with PyTorch and
//! describes the result.

use crate::Res;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// What stands on the stack while the list of tensors is read.
#[derive(Clone)]
enum Value {
    Mark,
    Text(String),
    Number(usize),
    Group(Vec<Value>),
    /// Something that does not matter here.
    Other,
}

struct Tensor {
    name: String,
    /// The part of the file with its numbers.
    part: String,
    shape: Vec<usize>,
}

/// Where the parts of a zip file begin, for parts that are not packed.
fn parts(f: &mut File) -> Res<HashMap<String, (u64, usize)>> {
    let size = f.metadata()?.len();
    let from = size.saturating_sub(66_000);
    let mut end = vec![];
    f.seek(SeekFrom::Start(from))?;
    f.read_to_end(&mut end)?;
    let n = |b: &[u8], at: usize, len: usize| b[at..at + len].iter().rev().fold(0usize, |v, &b| v << 8 | b as usize);
    let at = end.windows(4).rposition(|w| w == b"PK\x05\x06").filter(|at| at + 22 <= end.len()).ok_or("this is not a zip file")?;
    let (count, len, start) = (n(&end, at + 10, 2), n(&end, at + 12, 4), n(&end, at + 16, 4));
    let mut list = vec![0; len];
    f.seek(SeekFrom::Start(start as u64))?;
    f.read_exact(&mut list)?;
    let (mut all, mut b) = (HashMap::new(), &list[..]);
    for _ in 0..count {
        if b.len() < 46 || !b.starts_with(b"PK\x01\x02") || n(b, 10, 2) != 0 {
            return Err("unexpected parts in the file".into());
        }
        let (size, name) = (n(b, 24, 4), n(b, 28, 2));
        // Without the name of the folder that holds everything.
        let title = String::from_utf8_lossy(&b[46..46 + name]).split_once('/').map_or(String::new(), |(_, t)| t.into());
        let place = n(b, 42, 4) as u64;
        let mut head = [0; 30];
        f.seek(SeekFrom::Start(place))?;
        f.read_exact(&mut head)?;
        all.insert(title, (place + 30 + (n(&head, 26, 2) + n(&head, 28, 2)) as u64, size));
        b = &b[46 + name + n(b, 30, 2) + n(b, 32, 2)..];
    }
    Ok(all)
}

/// Reads the names, places and shapes of the tensors. The file says that in the
/// language of Python's "pickle"; nothing it asks to run is run.
fn tensors(d: &[u8]) -> Option<Vec<Tensor>> {
    use Value::*;
    let (mut at, mut stack, mut kept) = (0, vec![], HashMap::new());
    let mut take = |n: usize| {
        at += n;
        d.get(at - n..at)
    };
    let number = |b: &[u8]| b.iter().rev().fold(0usize, |v, &b| v << 8 | b as usize);
    let since_mark = |s: &mut Vec<Value>| {
        let from = s.iter().rposition(|v| matches!(v, Mark))?;
        let group = s.split_off(from + 1);
        s.pop();
        Some(group)
    };
    let mut all = vec![];
    // A name, and then what is stored under it.
    let mut pair = |name: Value, v: Value| {
        if let (Text(name), Group(v)) = (name, v) {
            if let [Text(part), Group(shape)] = &v[..] {
                let shape = shape.iter().map(|v| if let Number(n) = v { *n } else { 0 }).collect();
                all.push(Tensor { name, part: part.clone(), shape });
            }
        }
    };
    loop {
        match take(1)?[0] {
            b'.' => return Some(all),
            0x80 => drop(take(1)?),
            b'c' => {
                for _ in 0..2 {
                    while take(1)?[0] != b'\n' {}
                }
                stack.push(Other);
            }
            b'(' => stack.push(Mark),
            b'}' | b']' | 0x88 | 0x89 | b'N' => stack.push(Other),
            b')' => stack.push(Group(vec![])),
            b'X' => {
                let n = number(take(4)?);
                stack.push(Text(String::from_utf8(take(n)?.into()).ok()?));
            }
            b'K' => stack.push(Number(number(take(1)?))),
            b'M' => stack.push(Number(number(take(2)?))),
            b'J' => stack.push(Number(number(take(4)?))),
            b't' => {
                let g = since_mark(&mut stack)?;
                stack.push(Group(g));
            }
            c @ 0x85..=0x87 => {
                let g = stack.split_off(stack.len().checked_sub(c as usize - 0x84)?);
                stack.push(Group(g));
            }
            // Keeps a value under a number, and brings it back.
            c @ (b'q' | b'r') => {
                let i = number(take(if c == b'q' { 1 } else { 4 })?);
                kept.insert(i, stack.last()?.clone());
            }
            c @ (b'h' | b'j') => stack.push(kept.get(&number(take(if c == b'h' { 1 } else { 4 })?))?.clone()),
            // Numbers stored elsewhere: "storage", their type, the name of the part...
            b'Q' => {
                let Group(g) = stack.pop()? else { return None };
                stack.push(g.get(2)?.clone());
            }
            // Something to be made, here a tensor: its part, where it begins there,
            // its shape...
            b'R' => {
                let (Group(g), _) = (stack.pop()?, stack.pop()?) else { return None };
                stack.push(match &g[..] {
                    [Text(part), Number(0), Group(shape), ..] => Group(vec![Text(format!("data/{part}")), Group(shape.clone())]),
                    _ => Other,
                });
            }
            b's' => {
                let (v, name) = (stack.pop()?, stack.pop()?);
                pair(name, v);
            }
            b'u' => {
                let mut g = since_mark(&mut stack)?.into_iter();
                while let (Some(name), Some(v)) = (g.next(), g.next()) {
                    pair(name, v);
                }
            }
            b'b' => drop(stack.pop()?),
            _ => return None,
        }
    }
}

/// The nearest number of 16 bits; of two that are as near, the even one.
fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let (sign, e, m) = ((b >> 16 & 0x8000) as u16, (b >> 23 & 255) as i32 - 112, b & 0x7f_ffff);
    let round = |m: u32, by: u32| {
        let (whole, rest, middle) = (m >> by, m & ((1 << by) - 1), 1 << (by - 1));
        whole + (rest > middle || rest == middle && whole & 1 == 1) as u32
    };
    sign | match e {
        // A carry goes over into the next power of two, which is right.
        1..=30 => round((e as u32) << 23 | m, 13) as u16,
        -10..=0 => round(m | 0x80_0000, (14 - e) as u32) as u16,
        31.. => 0x7c00,
        _ => 0,
    }
}

/// The first of 1025 frequencies and the number of them, for each of 60 bands, as in
/// the mel filters of librosa.
fn bands() -> Vec<[usize; 2]> {
    const N: usize = 60;
    let (line, step) = (200.0f64 / 3.0, 6.4f64.ln() / 27.0);
    let top = 1000.0 / line + 22.05f64.ln() / step;
    let edge = |i: usize| {
        let e = top * i as f64 / (N + 1) as f64;
        if e >= 1000.0 / line { 1000.0 * (step * (e - 1000.0 / line)).exp() } else { e * line }
    };
    let inside = |b: usize, i: usize| {
        let f = i as f64 * 44100.0 / 2048.0;
        f > edge(b) && f < edge(b + 2) || (b, i) == (0, 0) || (b, i) == (N - 1, 1024)
    };
    (0..N).map(|b| {
        let all: Vec<usize> = (0..=1024).filter(|&i| inside(b, i)).collect();
        [all[0], all.len()]
    }).collect()
}

/// `far` gets how much of the work is done, and how much there is.
pub fn convert(from: &Path, to: &Path, mut far: impl FnMut(u64, u64)) -> Res<()> {
    let mut f = File::open(from)?;
    let parts = parts(&mut f)?;
    let mut part = |name: &str| -> Res<Vec<u8>> {
        let &(at, size) = parts.get(name).ok_or("a part of the file is missing")?;
        let mut d = vec![0; size];
        f.seek(SeekFrom::Start(at))?;
        f.read_exact(&mut d)?;
        Ok(d)
    };
    let mut list = tensors(&part("data.pkl")?).ok_or("the list of the tensors cannot be read")?;
    // Where each number stands in time; the program knows that itself.
    list.retain(|t| !t.name.ends_with("rotary_embed.freqs"));
    let mut out = BufWriter::with_capacity(1 << 20, File::create(to)?);
    out.write_all(b"MMW2")?;
    out.write_all(&(list.len() as u32 + 1).to_le_bytes())?;
    let mut write = |name: &str, shape: &[usize], numbers: &[u16]| -> std::io::Result<()> {
        out.write_all(&[name.len() as u8])?;
        out.write_all(name.as_bytes())?;
        out.write_all(&[shape.len() as u8])?;
        shape.iter().try_for_each(|&n| out.write_all(&(n as u32).to_le_bytes()))?;
        out.write_all(&[0])?;
        out.write_all(&numbers.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    };
    let bands: Vec<u16> = bands().concat().iter().map(|&v| half(v as f32)).collect();
    write("bands", &[bands.len() / 2, 2], &bands)?;
    let (total, mut done) = (list.iter().map(|t| t.shape.iter().product::<usize>() as u64).sum(), 0);
    for t in &list {
        let d = part(&t.part)?;
        let n = t.shape.iter().product::<usize>();
        if d.len() != 4 * n {
            return Err("a part of the file has another size".into());
        }
        let numbers: Vec<u16> = d.chunks_exact(4).map(|b| half(f32::from_le_bytes(b.try_into().unwrap()))).collect();
        let name = t.name.replace("mask_estimators.0.to_freqs", "mask").replace("band_split.to_features", "split");
        if let [rows, columns] = t.shape[..] {
            // Turned, and both sides filled up with zeros to a multiple of 16.
            let (high, wide) = (columns.next_multiple_of(16), rows.next_multiple_of(16));
            let mut turned = vec![0; high * wide];
            for (r, row) in numbers.chunks_exact(columns).enumerate() {
                row.iter().enumerate().for_each(|(c, v)| turned[c * wide + r] = *v);
            }
            write(&name, &[high, wide], &turned)?;
        } else {
            write(&name, &t.shape, &numbers)?;
        }
        done += n as u64;
        far(done, total);
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_rounded_to_the_nearest() {
        for (v, h) in [(0.0, 0), (-0.0, 0x8000), (1.0, 0x3c00), (-2.0, 0xc000), (65504.0, 0x7bff), (1e9, 0x7c00), (5.960_464_5e-8, 1), (2.9e-8, 0), (6.1e-5, 0x3ff), (1e-12, 0)] {
            assert_eq!(half(v), h, "{v}");
        }
        // In the middle between two: to the even one.
        assert_eq!((half(1.0 + 1.0 / 2048.0), half(1.0 + 3.0 / 2048.0)), (0x3c00, 0x3c02));
        // Into the next power of two.
        assert_eq!(half(1.999_9), 0x4000);
    }

    #[test]
    fn bands_cover_every_frequency() {
        let b = bands();
        assert_eq!((b.len(), b[0][0], b[59][0] + b[59][1]), (60, 0, 1025));
        assert!(b.windows(2).all(|w| w[1][0] <= w[0][0] + w[0][1]));
    }
}
