//! Reads the weight files; `tools/weights.py` describes and writes them.

use std::collections::HashMap;

/// The most frequent multiples have shares of 2^BITS.
const BITS: u32 = 14;

/// The tensors of a file, unpacked when they are taken.
pub(crate) struct Weights<'a>(HashMap<&'a str, (Vec<usize>, Numbers<'a>)>);

enum Numbers<'a> {
    Half(&'a [u8]),
    Squeezed { step: f32, low: i32, shares: Vec<u16>, words: &'a [u8] },
}

struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        a
    }

    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
}

fn half(h: u16) -> f32 {
    let (s, e, m) = ((h as u32 >> 15) << 31, (h >> 10) & 31, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15) };
    f32::from_bits(v.to_bits() | s)
}

impl<'a> Weights<'a> {
    pub(crate) fn parse(d: &'a [u8]) -> Weights<'a> {
        let mut d = Bytes(d);
        assert_eq!(d.take(4), b"MMW2", "bad weight file");
        let n = d.u32();
        let one = |_| {
            let len = d.u8() as usize;
            let name = std::str::from_utf8(d.take(len)).unwrap();
            let rank = d.u8();
            let shape: Vec<usize> = (0..rank).map(|_| d.u32() as usize).collect();
            let numbers = if d.u8() == 0 {
                Numbers::Half(d.take(2 * shape.iter().product::<usize>()))
            } else {
                let (step, low) = (f32::from_bits(d.u32()), d.u32() as i32);
                let n = u16::from_le_bytes(d.take(2).try_into().unwrap());
                let mut share = |_| match d.u8() as u16 {
                    a if a < 128 => a,
                    a => a & 127 | (d.u8() as u16) << 7,
                };
                let shares = (0..n).map(&mut share).collect();
                let words = d.u32() as usize;
                Numbers::Squeezed { step, low, shares, words: d.take(2 * words) }
            };
            (name, (shape, numbers))
        };
        Weights((0..n).map(one).collect())
    }

    pub(crate) fn names(&self) -> Vec<&str> {
        self.0.keys().copied().collect()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The numbers of a tensor that is stored in half precision, as they are.
    pub(crate) fn take_half(&mut self, name: &str) -> impl Iterator<Item = u16> + 'a {
        match self.0.remove(name) {
            Some((_, Numbers::Half(b))) => b.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])),
            _ => panic!("missing weight {name}"),
        }
    }

    /// Shape and numbers of one tensor.
    pub(crate) fn take(&mut self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let (shape, numbers) = self.0.remove(name).unwrap_or_else(|| panic!("missing weight {name}"));
        let data = match numbers {
            Numbers::Half(b) => b.chunks_exact(2).map(|b| half(u16::from_le_bytes([b[0], b[1]]))).collect(),
            Numbers::Squeezed { step, low, shares, words } => unsqueeze(step, low, &shares, words, shape.iter().product()),
        };
        (shape, data)
    }
}

/// Undoes the entropy coder (rANS) in `tools/weights.py`.
fn unsqueeze(step: f32, low: i32, shares: &[u16], words: &[u8], n: usize) -> Vec<f32> {
    // For every remainder: the number, its share, and the place within it.
    let mut table = Vec::with_capacity(1 << BITS);
    for (i, &share) in shares.iter().enumerate() {
        let v = (low + i as i32) as f32 * step;
        table.extend((0..share).map(|at| (v, share, at)));
    }
    let table: &[(f32, u16, u16); 1 << BITS] = table.as_slice().try_into().expect("bad weight file");
    let mut words = words.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32);
    let mut next = || words.next().expect("bad weight file");
    let mut x = next() << 16 | next();
    let mut one = |_| {
        let (v, share, at) = table[(x & ((1 << BITS) - 1)) as usize];
        x = share as u32 * (x >> BITS) + at as u32;
        if x < 1 << 16 {
            x = x << 16 | next();
        }
        v
    };
    (0..n).map(&mut one).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_half_precision() {
        for (h, v) in [(0x3c00, 1.0), (0xc000, -2.0), (0x3555, 0.333_251_95), (0x0001, 5.960_464_5e-8), (0x8000, 0.0)] {
            assert_eq!(half(h), v);
        }
    }

    #[test]
    fn reads_squeezed_numbers() {
        // Written by tools/weights.py: store("a", sin(0..2500) * (1 + 0..2500 / 500), 40)
        let mut w = Weights::parse(include_bytes!("../tests/data/weights.bin"));
        let (shape, v) = w.take("a");
        assert_eq!(shape, [50, 50]);
        let want = (0..2500).map(|i| (i as f64).sin() * (1.0 + i as f64 / 500.0));
        assert!(v.iter().zip(want).all(|(a, b)| (*a as f64 - b).abs() < 0.05));
    }
}
