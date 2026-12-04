//! Python `difflib.SequenceMatcher` compatible opcodes (no junk, no autojunk).
//!
//! The alignment port depends on exact opcode boundaries, so a Myers/patience
//! implementation is not a substitute.

use std::collections::HashMap;
use std::hash::Hash;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tag {
    Equal,
    Replace,
    Delete,
    Insert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opcode {
    pub tag: Tag,
    pub a_start: usize,
    pub a_end: usize,
    pub b_start: usize,
    pub b_end: usize,
}

fn find_longest_match<T: Eq + Hash>(
    a: &[T],
    b: &[T],
    b2j: &HashMap<&T, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut best_i, mut best_j, mut best_size) = (alo, blo, 0);
    let mut j2len: Vec<usize> = vec![0; bhi];
    let mut new_j2len: Vec<usize> = vec![0; bhi];
    for (i, item) in a.iter().enumerate().take(ahi).skip(alo) {
        new_j2len.fill(0);
        if let Some(indices) = b2j.get(item) {
            for &j in indices {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let size = if j > 0 { j2len[j - 1] + 1 } else { 1 };
                new_j2len[j] = size;
                if size > best_size {
                    best_i = i + 1 - size;
                    best_j = j + 1 - size;
                    best_size = size;
                }
            }
        }
        std::mem::swap(&mut j2len, &mut new_j2len);
    }

    while best_i > alo && best_j > blo && a[best_i - 1] == b[best_j - 1] {
        best_i -= 1;
        best_j -= 1;
        best_size += 1;
    }
    while best_i + best_size < ahi
        && best_j + best_size < bhi
        && a[best_i + best_size] == b[best_j + best_size]
    {
        best_size += 1;
    }
    (best_i, best_j, best_size)
}

/// Matching blocks including the `(len(a), len(b), 0)` sentinel.
pub fn matching_blocks<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<(usize, usize, usize)> {
    let mut b2j: HashMap<&T, Vec<usize>> = HashMap::new();
    for (index, item) in b.iter().enumerate() {
        b2j.entry(item).or_default().push(index);
    }

    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    let mut raw: Vec<(usize, usize, usize)> = Vec::new();
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let matched = find_longest_match(a, b, &b2j, alo, ahi, blo, bhi);
        let (i, j, size) = matched;
        if size > 0 {
            raw.push(matched);
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + size < ahi && j + size < bhi {
                queue.push((i + size, ahi, j + size, bhi));
            }
        }
    }
    raw.sort_unstable();

    let mut merged: Vec<(usize, usize, usize)> = Vec::new();
    let (mut i1, mut j1, mut k1) = (0usize, 0usize, 0usize);
    for (i2, j2, k2) in raw {
        if i1 + k1 == i2 && j1 + k1 == j2 {
            k1 += k2;
        } else {
            if k1 > 0 {
                merged.push((i1, j1, k1));
            }
            (i1, j1, k1) = (i2, j2, k2);
        }
    }
    if k1 > 0 {
        merged.push((i1, j1, k1));
    }
    merged.push((a.len(), b.len(), 0));
    merged
}

// `matching_blocks` returns the sentinel, so `matching_blocks(...)[..n-1]` is the
// caller-visible list. `raw_blocks` exists to make that intent explicit.
pub fn raw_blocks<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<(usize, usize, usize)> {
    let mut blocks = matching_blocks(a, b);
    blocks.pop();
    blocks
}

pub fn opcodes<T: Eq + Hash>(a: &[T], b: &[T]) -> Vec<Opcode> {
    let mut result = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    // Include the sentinel so trailing delete/insert ranges are emitted.
    for (a_start, b_start, size) in matching_blocks(a, b) {
        let mut tag = None;
        if i < a_start && j < b_start {
            tag = Some(Tag::Replace);
        } else if i < a_start {
            tag = Some(Tag::Delete);
        } else if j < b_start {
            tag = Some(Tag::Insert);
        }
        if let Some(tag) = tag {
            result.push(Opcode {
                tag,
                a_start: i,
                a_end: a_start,
                b_start: j,
                b_end: b_start,
            });
        }
        if size > 0 {
            result.push(Opcode {
                tag: Tag::Equal,
                a_start,
                a_end: a_start + size,
                b_start,
                b_end: b_start + size,
            });
        }
        (i, j) = (a_start + size, b_start + size);
    }
    result
}

/// `2 * matches / total`, or 1.0 for two empty sequences.
pub fn ratio<T: Eq + Hash>(a: &[T], b: &[T]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let matches: usize = raw_blocks(a, b).iter().map(|(_, _, size)| size).sum();
    2.0 * matches as f64 / (a.len() + b.len()) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<&str> {
        text.split_whitespace().collect()
    }

    #[test]
    fn equal_sequences() {
        let a = words("a b c");
        assert_eq!(
            opcodes(&a, &a),
            vec![Opcode {
                tag: Tag::Equal,
                a_start: 0,
                a_end: 3,
                b_start: 0,
                b_end: 3
            }]
        );
        assert_eq!(ratio(&a, &a), 1.0);
    }

    #[test]
    fn replace_and_delete() {
        let a = words("one two three four");
        let b = words("one X three");
        let codes = opcodes(&a, &b);
        assert_eq!(
            codes,
            vec![
                Opcode {
                    tag: Tag::Equal,
                    a_start: 0,
                    a_end: 1,
                    b_start: 0,
                    b_end: 1
                },
                Opcode {
                    tag: Tag::Replace,
                    a_start: 1,
                    a_end: 2,
                    b_start: 1,
                    b_end: 2
                },
                Opcode {
                    tag: Tag::Equal,
                    a_start: 2,
                    a_end: 3,
                    b_start: 2,
                    b_end: 3
                },
                Opcode {
                    tag: Tag::Delete,
                    a_start: 3,
                    a_end: 4,
                    b_start: 3,
                    b_end: 3
                },
            ]
        );
        assert!((ratio(&a, &b) - 4.0 / 7.0).abs() < 1e-9);
    }

    #[test]
    fn repeated_phrases_pick_earliest_match() {
        let a = words("the body the body");
        let b = words("the body");
        let codes = opcodes(&a, &b);
        assert_eq!(codes[0].tag, Tag::Equal);
        assert_eq!(codes[0].a_start, 0);
        assert_eq!(codes[0].b_start, 0);
        assert_eq!(codes.last().unwrap().tag, Tag::Delete);
    }
}
