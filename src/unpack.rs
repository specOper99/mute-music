//! Unpacks gzip files (RFC 1951 and 1952).

/// The code words of one table: how many there are of each length, and what they
/// mean, in order.
struct Codes {
    count: [u16; 16],
    means: Vec<u16>,
}

impl Codes {
    fn new(lengths: &[u8]) -> Codes {
        let mut count = [0; 16];
        lengths.iter().for_each(|&l| count[l as usize] += 1);
        count[0] = 0;
        let mut means: Vec<u16> = (0..lengths.len() as u16).filter(|&i| lengths[i as usize] > 0).collect();
        means.sort_by_key(|&i| lengths[i as usize]);
        Codes { count, means }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
    held: u32,
    have: u32,
}

impl Bits<'_> {
    fn take(&mut self, n: u32) -> Option<u32> {
        while self.have < n {
            self.held |= (*self.data.get(self.at)? as u32) << self.have;
            (self.at, self.have) = (self.at + 1, self.have + 8);
        }
        let v = self.held & ((1 << n) - 1);
        (self.held, self.have) = (self.held >> n, self.have - n);
        Some(v)
    }

    fn word(&mut self, c: &Codes) -> Option<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for &n in &c.count[1..] {
            code |= self.take(1)? as i32;
            if code - (n as i32) < first {
                return c.means.get((index + code - first) as usize).copied();
            }
            index += n as i32;
            (first, code) = ((first + n as i32) << 1, code << 1);
        }
        None
    }
}

/// None if this is not a complete gzip file.
pub fn gunzip(d: &[u8]) -> Option<Vec<u8>> {
    if d.len() < 18 || d[..3] != [31, 139, 8] {
        return None;
    }
    let (flags, mut at) = (d[3], 10);
    if flags & 4 != 0 {
        at += 2 + u16::from_le_bytes([d[10], d[11]]) as usize;
    }
    // A name and a comment, each with a zero at the end.
    for flag in [8, 16] {
        if flags & flag != 0 {
            at += d.get(at..)?.iter().position(|&b| b == 0)? + 1;
        }
    }
    if flags & 2 != 0 {
        at += 2;
    }
    let size = u32::from_le_bytes(d[d.len() - 4..].try_into().unwrap());
    let out = inflate(d.get(at..d.len() - 8)?, size as usize)?;
    (out.len() as u32 == size).then_some(out)
}

fn inflate(data: &[u8], size: usize) -> Option<Vec<u8>> {
    const LENGTH: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
    const ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
    let mut b = Bits { data, at: 0, held: 0, have: 0 };
    let mut out: Vec<u8> = Vec::with_capacity(size.min(1 << 28));
    loop {
        let last = b.take(1)? == 1;
        let (words, far) = match b.take(2)? {
            0 => {
                (b.held, b.have) = (0, 0);
                let n = u16::from_le_bytes(data.get(b.at..b.at + 2)?.try_into().unwrap()) as usize;
                out.extend(data.get(b.at + 4..b.at + 4 + n)?);
                b.at += 4 + n;
                if last {
                    return Some(out);
                }
                continue;
            }
            1 => {
                let l: Vec<u8> = (0..288).map(|i| match i { 0..=143 => 8, 144..=255 => 9, 256..=279 => 7, _ => 8 }).collect();
                (Codes::new(&l), Codes::new(&[5; 30]))
            }
            2 => {
                let (n, m, k) = (b.take(5)? as usize + 257, b.take(5)? as usize + 1, b.take(4)? as usize + 4);
                let mut l = [0u8; 19];
                for &i in &ORDER[..k] {
                    l[i] = b.take(3)? as u8;
                }
                let c = Codes::new(&l);
                let mut l = Vec::with_capacity(n + m);
                while l.len() < n + m {
                    let (v, times) = match b.word(&c)? {
                        16 => (*l.last()?, 3 + b.take(2)?),
                        17 => (0, 3 + b.take(3)?),
                        18 => (0, 11 + b.take(7)?),
                        v => (v as u8, 1),
                    };
                    l.extend((0..times).map(|_| v));
                }
                (Codes::new(&l[..n]), Codes::new(&l[n..n + m]))
            }
            _ => return None,
        };
        loop {
            match b.word(&words)? {
                v @ 0..=255 => out.push(v as u8),
                256 => break,
                v => {
                    let i = v as usize - 257;
                    // How many more bits say the rest of the length.
                    let more = if (8..28).contains(&i) { i as u32 / 4 - 1 } else { 0 };
                    let n = *LENGTH.get(i)? as usize + b.take(more)? as usize;
                    let d = b.word(&far)? as u32;
                    let more = (d / 2).saturating_sub(1);
                    let back = if d < 4 { d + 1 } else { ((2 + d % 2) << more) + 1 + b.take(more)? } as usize;
                    let from = out.len().checked_sub(back)?;
                    for i in from..from + n {
                        out.push(out[i]);
                    }
                }
            }
        }
        if last {
            return Some(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpacks_what_gzip_packed() {
        // "Peace be upon you. " forty times, by gzip -9n and by gzip -1 with a name.
        let text = "Peace be upon you. ".repeat(40);
        for f in [&include_bytes!("../tests/data/peace9.gz")[..], include_bytes!("../tests/data/peace1.gz")] {
            assert_eq!(gunzip(f).unwrap(), text.as_bytes());
            assert!(gunzip(&f[..f.len() - 9]).is_none(), "not complete");
        }
        assert_eq!(gunzip(include_bytes!("../tests/data/numbers.gz")).unwrap(), (0..3000).map(|i| format!("{}\n", i * i)).collect::<String>().as_bytes());
        assert!(gunzip(b"not packed at all, just words").is_none());
    }
}
