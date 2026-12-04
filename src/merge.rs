//! Frame readings → cues, mirroring `hardsub_ocr.merge_frames`.

use std::collections::{BTreeSet, HashMap};

use crate::cue::{Cue, round2};

use crate::filter::drop_non_dialogue;
use crate::gray::BandTrack;
use crate::text::{clean_line, consensus, letters, same_caption};

const REPEAT_GAP_S: f64 = 0.5;

struct Group {
    first: f64,
    last: f64,
    reads: Vec<Vec<String>>,
    after_gap: bool,
}

/// Drops persistent short lines (watermarks, logos, signage) present in at
/// least 40% of frames that have text.
fn drop_persistent_lines(frames: Vec<(f64, Vec<String>)>) -> Vec<(f64, Vec<String>)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (_, lines) in &frames {
        let keys: BTreeSet<String> = lines
            .iter()
            .filter(|line| line.split_whitespace().count() <= 3)
            .map(|line| letters(line))
            .collect();
        for key in keys {
            *counts.entry(key).or_default() += 1;
        }
    }
    let with_text = frames.iter().filter(|(_, lines)| !lines.is_empty()).count();
    let persistent: BTreeSet<String> = counts
        .into_iter()
        .filter(|(key, count)| {
            !key.is_empty() && *count as f64 >= 5.0_f64.max(0.4 * with_text as f64)
        })
        .map(|(key, _)| key)
        .collect();
    if persistent.is_empty() {
        return frames;
    }
    frames
        .into_iter()
        .map(|(at, lines)| {
            (
                at,
                lines
                    .into_iter()
                    .filter(|line| !persistent.contains(&letters(line)))
                    .collect(),
            )
        })
        .collect()
}

/// Merges identical readings split by a one- or two-frame gap.
fn merge_repeats(cues: Vec<Cue>) -> Vec<Cue> {
    let mut out: Vec<Cue> = Vec::new();
    for cue in cues {
        if let Some(last) = out.last_mut()
            && cue.start - last.end <= REPEAT_GAP_S
            && letters(&cue.text) == letters(&last.text)
        {
            last.end = cue.end;
            continue;
        }
        out.push(cue);
    }
    out
}

/// Cleans each reading, drops persistent lines, groups equal captions and
/// derives cue boundaries from the band track when available.
#[must_use]
pub fn merge_frames(
    seq: &[(f64, Vec<String>)],
    duration: f64,
    step: f64,
    band: Option<&BandTrack>,
) -> Vec<Cue> {
    let frames: Vec<(f64, Vec<String>)> = seq
        .iter()
        .map(|(at, lines)| {
            (
                *at,
                lines
                    .iter()
                    .filter_map(|line| {
                        let cleaned = clean_line(line);
                        (!cleaned.is_empty()).then_some(cleaned)
                    })
                    .collect(),
            )
        })
        .collect();
    let frames = drop_persistent_lines(frames);

    let mut groups: Vec<Group> = Vec::new();
    let mut current: Option<usize> = None;
    let mut previous_at: Option<f64> = None;
    for (at, lines) in &frames {
        if lines.is_empty() {
            current = None;
        } else if current.is_none() {
            groups.push(Group {
                first: *at,
                last: *at,
                reads: vec![lines.clone()],
                after_gap: true,
            });
            current = Some(groups.len() - 1);
        } else {
            // The previous branch ruled out `current.is_none()`, so this is Some.
            let Some(index) = current else {
                continue;
            };
            let changed =
                band.and_then(|band| previous_at.and_then(|previous| band.changed(previous, *at)));
            let group = &mut groups[index];
            // `reads` groups start as `vec![lines.clone()]` and only grow.
            if group
                .reads
                .last()
                .is_some_and(|last| same_caption(last, lines, changed))
            {
                group.last = *at;
                group.reads.push(lines.clone());
            } else {
                groups.push(Group {
                    first: *at,
                    last: *at,
                    reads: vec![lines.clone()],
                    after_gap: false,
                });
                current = Some(groups.len() - 1);
            }
        }
        previous_at = Some(*at);
    }

    let mut cues: Vec<Cue> = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let text = consensus(&group.reads);
        if text.is_empty() {
            continue;
        }
        let start = band
            .and_then(|band| band.edge(group.first - step, group.first))
            .unwrap_or_else(|| {
                if group.after_gap {
                    group.first - step / 2.0
                } else {
                    group.first
                }
            });
        let end = band
            .and_then(|band| band.edge(group.last, group.last + step))
            .unwrap_or_else(|| {
                let following = groups.get(index + 1);
                match following {
                    Some(next) if !next.after_gap => next.first,
                    _ => group.last + step / 2.0,
                }
            });
        let start = match cues.last() {
            Some(last) if start < last.end => last.end,
            _ => start,
        };
        let start = start.max(0.0);
        let end = end.min(duration);
        if end - start < 0.05 {
            continue;
        }
        cues.push(Cue::new(round2(start), round2(end), text));
    }
    merge_repeats(cues)
}

/// Inserts an empty reading at a span boundary so a caption cannot stretch
/// across an unscanned gap.
#[must_use]
pub fn with_span_gaps(
    readings: &[(f64, Vec<String>)],
    spans: &[(f64, f64)],
) -> Vec<(f64, Vec<String>)> {
    let mut seq: Vec<(f64, Vec<String>)> = Vec::new();
    for (at, lines) in readings {
        if let Some(&(last_at, _)) = seq.last() {
            let boundary = spans
                .iter()
                .map(|&(_, end)| end)
                .filter(|&end| last_at < end && end <= *at)
                // Boundaries come from span endpoints and are never NaN; total_cmp avoids unwrap.
                .min_by(|left, right| left.total_cmp(right));
            if let Some(boundary) = boundary {
                seq.push((boundary, Vec::new()));
            }
        }
        seq.push((*at, lines.clone()));
    }
    seq
}

/// Same-timeline merge: primary wins, extra only fills gaps.
#[must_use]
pub fn merge_cues(primary: &[Cue], extra: &[Cue], gap: f64) -> Vec<Cue> {
    if extra.is_empty() {
        return primary.to_vec();
    }
    if primary.is_empty() {
        return extra.to_vec();
    }
    let mut kept = primary.to_vec();
    let mut spans: Vec<(f64, f64)> = primary.iter().map(|cue| (cue.start, cue.end)).collect();
    for cue in extra {
        if spans
            .iter()
            .any(|(start, end)| cue.start < end + gap && start - gap < cue.end)
        {
            continue;
        }
        kept.push(cue.clone());
        spans.push((cue.start, cue.end));
    }
    kept.sort_by(|left, right| {
        left.start
            .partial_cmp(&right.start)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    kept
}

/// `extract_cues` without the engine and ffmpeg adapters.
#[must_use]
pub fn cues_from_readings(
    readings: &[(f64, Vec<String>)],
    spans: &[(f64, f64)],
    duration: f64,
    step: f64,
    band: Option<&BandTrack>,
) -> Vec<Cue> {
    let seq = with_span_gaps(readings, spans);
    // Coarse scans (>= 1 s) only ask whether a hard subtitle exists, so
    // skip the band decode and uses midpoint boundaries.
    let band = band.filter(|_| step < 1.0);
    drop_non_dialogue(merge_frames(&seq, duration, step, band))
}
