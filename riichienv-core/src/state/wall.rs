use rand::prelude::*;
use rand::rngs::StdRng;
use rand_chacha::ChaCha20Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::TILES_4P;

/// Wall state for 4-player mahjong (136 tiles).
#[derive(Debug, Clone)]
pub struct WallState {
    pub tiles: Vec<u8>,
    pub dora_indicators: Vec<u8>,
    pub rinshan_draw_count: u8,
    pub pending_kan_dora_count: u8,
    pub drawable_count: u8,
    pub wall_digest: String,
    pub salt: String,
    pub seed: Option<u64>,
    pub hand_index: u64,
}

impl WallState {
    pub fn new(seed: Option<u64>) -> Self {
        Self {
            tiles: Vec::new(),
            dora_indicators: Vec::new(),
            rinshan_draw_count: 0,
            pending_kan_dora_count: 0,
            drawable_count: 0,
            wall_digest: String::new(),
            salt: String::new(),
            seed,
            hand_index: 0,
        }
    }

    /// Re-seed the legacy shuffle: the hand counter starts over as well.
    pub fn set_seed(&mut self, seed: Option<u64>) {
        self.seed = seed;
        self.hand_index = 0;
    }

    pub fn shuffle(&mut self) {
        let mut w: Vec<u8> = (0..TILES_4P as u8).collect();
        let mut rng = if let Some(episode_seed) = self.seed {
            let hand_seed = splitmix64(episode_seed.wrapping_add(self.hand_index));
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::seed_from_u64(hand_seed)
        } else {
            self.hand_index = self.hand_index.wrapping_add(1);
            StdRng::from_rng(&mut rand::rng())
        };

        w.shuffle(&mut rng);
        self.salt = format!("{:016x}", rng.next_u64());

        let mut hasher = Sha256::new();
        hasher.update(self.salt.as_bytes());
        for &t in &w {
            hasher.update([t]);
        }
        self.wall_digest = format!("{:x}", hasher.finalize());

        w.reverse();
        self.tiles = w;

        self.dora_indicators.clear();
        if self.tiles.len() > 5 {
            self.dora_indicators.push(self.tiles[4]);
        }
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }

    /// Load the deterministic wall of a round (see [`round_wall`]). `salt` is the game
    /// seed and `wall_digest` the SHA-256 of salt and permutation, as the legacy shuffle sets them.
    pub fn load_round_wall(&mut self, game_seed: u64, round_wind: u8, kyoku: u8, honba: u8) {
        let w = round_wall(game_seed, round_wind, kyoku, honba);
        self.salt = format!("{:016x}", game_seed);
        let mut hasher = Sha256::new();
        hasher.update(self.salt.as_bytes());
        hasher.update(&w);
        self.wall_digest = format!("{:x}", hasher.finalize());
        self.load_wall(w);
    }

    pub fn load_wall(&mut self, tiles: Vec<u8>) {
        let mut t = tiles;
        t.reverse();
        self.tiles = t;
        self.dora_indicators.clear();
        if self.tiles.len() > 5 {
            self.dora_indicators.push(self.tiles[4]);
        }
        self.rinshan_draw_count = 0;
        self.pending_kan_dora_count = 0;
        self.drawable_count = 0;
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Deterministic round walls and the wall layout
// ---------------------------------------------------------------------------

/// How a seeded game derives the wall of each round.
#[cfg_attr(
    feature = "python",
    pyo3::pyclass(module = "riichienv._riichienv", eq, eq_int, from_py_object)
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SeedMode {
    /// The wall of a round is a pure function of `(seed, round_wind, kyoku, honba)`,
    /// see [`round_wall`].
    #[default]
    PerRound = 0,
    /// The wall of the n-th hand dealt since the seed was set is `splitmix64(seed + n)`.
    Legacy = 1,
}

/// Number of tiles in a 4-player wall.
pub const WALL_SIZE: usize = 136;

const WALL_SEED_DOMAIN: &[u8] = b"riichienv-wall-v1";

/// Uniform value in `0..n` from `rng` by rejection sampling. Spelled out here, rather
/// than taken from `rand`, so that the walls do not depend on how `rand` shuffles.
fn bounded(rng: &mut ChaCha20Rng, n: u64) -> u64 {
    let zone = (u64::MAX / n) * n;
    loop {
        let x = rng.next_u64();
        if x < zone {
            return x % n;
        }
    }
}

/// The wall of one round as a pure function of the game seed and the round identity.
///
/// It does not depend on the hands played before or on the players' actions, so two
/// games that reach the same round and honba see the same wall.
///
/// The RNG is `ChaCha20Rng` seeded with `SHA-256(b"riichienv-wall-v1" || game_seed
/// (u64 LE) || round_wind (u32 LE) || kyoku (u32 LE) || honba (u32 LE))`, and the
/// permutation `[0, 1, .., 135]` is shuffled by Fisher-Yates from the back
/// (`for i in (1..136).rev() { swap(i, uniform(0..=i)) }`). `kyoku` is 1-based (oya + 1).
/// The result is in `load_wall` format (see [`WallLayout`]).
pub fn round_wall(game_seed: u64, round_wind: u8, kyoku: u8, honba: u8) -> Vec<u8> {
    let mut hasher = Sha256::new();
    hasher.update(WALL_SEED_DOMAIN);
    hasher.update(game_seed.to_le_bytes());
    hasher.update((round_wind as u32).to_le_bytes());
    hasher.update((kyoku as u32).to_le_bytes());
    hasher.update((honba as u32).to_le_bytes());
    let key: [u8; 32] = hasher.finalize().into();
    let mut rng = ChaCha20Rng::from_seed(key);
    let mut w: Vec<u8> = (0..WALL_SIZE as u8).collect();
    for i in (1..WALL_SIZE).rev() {
        let j = bounded(&mut rng, i as u64 + 1) as usize;
        w.swap(i, j);
    }
    w
}

/// Python access to [`round_wall`].
#[cfg(feature = "python")]
#[pyo3::pyfunction]
#[pyo3(name = "round_wall")]
pub fn round_wall_py(game_seed: u64, round_wind: u8, kyoku: u8, honba: u8) -> Vec<u32> {
    round_wall(game_seed, round_wind, kyoku, honba)
        .into_iter()
        .map(u32::from)
        .collect()
}
