// SPDX-License-Identifier: Apache-2.0
//! `start_round` and `start_from_events`.

mod common;

use common::{parse, play_out, scripted_step};
use riichienv_core::rule::GameRule;
use riichienv_core::state::GameState;
use riichienv_core::state::wall::{WallLayout, round_wall};
use serde_json::Value;

#[test]
fn start_round_equals_load_wall() {
    let w = round_wall(3, 1, 2, 1);
    let layout = WallLayout::from_permutation(&w).unwrap();
    let scores = [31000, 12000, 40000, 17000];
    let mut a = GameState::new(0, false, Some(1), 0, GameRule::default());
    let mut b = a.clone();
    a.reset();
    a._initialize_round(1, 1, 1, 2, Some(w), Some(scores.to_vec()));
    b.start_round(&layout, scores, 1, 1, 1, 2).unwrap();
    play_out(&mut a);
    play_out(&mut b);
    assert_eq!(a.mjai_log, b.mjai_log);
    assert!(b.start_round(&layout, scores, 1, 4, 0, 0).is_err());
}

#[test]
fn resume_from_every_decision_matches_the_original_round() {
    for seed in 0..12u64 {
        let w = round_wall(seed, 0, 1, 0);
        let layout = WallLayout::from_permutation(&w).unwrap();
        let mut orig = GameState::new(0, false, Some(1), 0, GameRule::default());
        orig.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
        let mut snaps = Vec::new();
        while !orig.is_done {
            snaps.push((orig.mjai_log.len(), orig.remaining_wall()));
            scripted_step(&mut orig);
        }
        let full = parse(&orig.mjai_log);
        for (n, rem) in snaps {
            let mut s = GameState::new(0, false, Some(1), 0, GameRule::default());
            s.start_from_events(&full[..n], &rem).unwrap();
            assert_eq!(
                &parse(&s.mjai_log)[1..n],
                &full[1..n],
                "seed {seed} cut {n}"
            );
            play_out(&mut s);
            assert_eq!(&parse(&s.mjai_log)[1..], &full[1..], "seed {seed} cut {n}");
        }
    }
}

#[test]
fn resume_rejects_a_wall_that_does_not_fit() {
    let layout = WallLayout::from_permutation(&round_wall(4, 0, 1, 0)).unwrap();
    let mut orig = GameState::new(0, false, Some(1), 0, GameRule::default());
    orig.start_round(&layout, [25000; 4], 0, 0, 0, 0).unwrap();
    for _ in 0..6 {
        scripted_step(&mut orig);
    }
    let events = parse(&orig.mjai_log);
    let rem = orig.remaining_wall();
    let mut s = GameState::new(0, false, Some(1), 0, GameRule::default());
    s.start_from_events(&events, &rem).unwrap();

    let mut dup = rem.clone();
    dup.live[1] = dup.live[0];
    assert!(
        s.start_from_events(&events, &dup)
            .unwrap_err()
            .contains("more than once")
    );
    let mut short = rem.clone();
    short.live.pop();
    assert!(
        s.start_from_events(&events, &short)
            .unwrap_err()
            .contains("live")
    );
    let mut hidden = events.clone();
    hidden[2]["pai"] = Value::String("?".into());
    assert!(
        s.start_from_events(&hidden, &rem)
            .unwrap_err()
            .contains("hidden")
    );
}
